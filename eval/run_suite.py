#!/usr/bin/env python3
"""Portable launcher for the non-interactive FHE Llama-3.1-8B-Instruct server (`nisrvv3`).

Coordinates the separated GPU server (`nisrvv3`) and CPU client daemon (`nicliopt`):
  - Client holds all secret keys (`a == b`, `s_lwe`, `s_br`) in its own process and generates
    public evaluation keys into anonymous memfds.
  - Server loads ONLY public evaluation keys (`secret_on_server = false`), stages public
    model tables into `$WORK_DIR/site`, receives the encrypted prompt in ONE upfront upload,
    runs autonomous FHE prefill + 32L decode + HY1 v3 128K argmax (`0` client rounds), and
    returns compact 17-bit `s_lwe` token ciphertexts (`57,188 B/tok`, mode 2) or audited
    selectors + logits + compact bits (mode 3).

Usage:
    python3 eval/run_suite.py <run_name> <mode> [<mode> ...]
    python3 eval/run_suite.py demo --prompts-file prompts.json --gen 16 --compact

Key environment variables (all configurable, zero hardcoded host paths):
    WORK_DIR         Runtime staging dir (contains lab/, site/, results/, tmp/; default: ./work)
    BIN_DIR          Directory containing built `nisrvv3` and `nicliopt` (default: $WORK_DIR/bin)
    LIB_DIR          Directory containing `libt1hs_opt.so` and companion .so libs (default: $WORK_DIR/lib)
    NI_PLANS_DIR     Directory with decoder JSON plans gm/share/gs/gi/hs/tail16.json
    NI_TABLES_DIR    Directory with gg/{full.f64,static.c128}, gv/{query.f64,bos.c128}, fv80n/{masks.f64,public.c128}
    NI_ASSETS_DIR    Directory containing `softplus.txt` (default: <repo>/assets)
    NI_STAGE_BASE    Directory with pre-exported Perseus `results/{ee,eh,em}` & `tmp/ee` stock files
    NI_FO_OVERLAY    Directory with `fo_tables/{gprogram.json,m0.map,m1.map}`
    NI_ADAPTERS_DIR  Optional path to Perseus decoder Python adapters (`direct/gv_weights.py`)
    NI_PROMPTS_DIR   Directory with benchmark prompt JSONs (`fresh.json`, `diverse12.json`, etc.)
    NI_BASE_CONFIG   Optional baseline `config.json` supplying default `T1_*` decoder env vars
    NI_RECIPE_ENV    Optional `t1em1.recipe.json` supplying `HW5X_*` / `TRACK_*` runtime env vars
    NI_SERVER        Server binary name inside $BIN_DIR (default: nisrvv3)
    NI_CLIENT        Client binary name inside $BIN_DIR (default: nicliopt)
    NI_ENV           Comma-separated KEY=VAL overrides passed to the server
    NI_TIMEOUT       Server startup timeout in seconds (default: 240)
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Default runtime flags corresponding to verified `nonint_e2e_v3` (`1.057 tok/s`, T1_GS=0).
DEFAULT_V3_OPTS = {
    "T1EM_RESIDENT": "run",
    "T1EM_RESCALE": "run",
    "T1EM_DELAY": "run",
    "T1_GS": "0",
    "T1_HN": "1",
    "T1_HS": "2",
    "T1_MIN": "64",
    "T1_RULE": "fv80n",
    "T1_TAIL": "16",
    "NI_FAST_BTS": "1",
    "NI_GM_FINISH": "1",
    "NI_RDIRECT": "5",
    "NI_MLUT": "1",
    "NI_ARG_GRAPH": "1",
    "NI_PROF": "0",
}

held_memfds = []


def read_json(p: Path):
    return json.loads(p.read_bytes())


def sha256_file(p: Path) -> str:
    with open(p, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def send_control(lab: Path, payload: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(str(lab / "client/control"))
        s.sendall((json.dumps(payload) + "\n").encode())
        res = s.makefile().readline()
        print(res, flush=True)
        return json.loads(res)


def stage_server_site(site: Path, lab: Path) -> None:
    """Stage public model tables and public evaluation key symlinks into `site`."""
    assert not (site / "server.sock").is_socket(), f"server socket already exists in {site}"
    if site.exists():
        shutil.rmtree(site)
    (site / "tmp/ee").mkdir(parents=True)
    (site / "tmp/cv").mkdir()
    (site / "results").mkdir()

    stage_base_env = os.environ.get("NI_STAGE_BASE")
    fo_overlay_env = os.environ.get("NI_FO_OVERLAY")
    tables_dir = Path(os.environ.get("NI_TABLES_DIR", str(REPO_ROOT / "tables")))
    plans_dir = Path(os.environ.get("NI_PLANS_DIR", str(REPO_ROOT / "assets/plans")))

    if stage_base_env:
        stock = Path(stage_base_env)
        fo = {}
        if fo_overlay_env:
            ov = Path(fo_overlay_env)
            fo = {
                "results/ee/gprogram.json": ov / "gprogram.json",
                "tmp/ee/m0.map": ov / "m0.map",
                "tmp/ee/m1.map": ov / "m1.map",
            }
        for parent in ("results/ee", "results/eh", "results/em", "tmp/ee"):
            (site / parent).mkdir(exist_ok=True)
            src_dir = stock / parent
            if src_dir.is_dir():
                for f in src_dir.iterdir():
                    k = f"{parent}/{f.name}"
                    (site / k).symlink_to(fo.get(k, f))

    def override(name: str, target: Path):
        dst = site / "tmp/ee" / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if not target.exists():
            raise FileNotFoundError(f"Required public table missing: {target}")
        dst.symlink_to(target)

    for rel_name, src_path in [
        ("masks.f64", tables_dir / "fv80n/masks.f64"),
        ("public.c128", tables_dir / "fv80n/public.c128"),
        ("ft_joint.json", plans_dir / "fv80n/ft_joint.json"),
    ]:
        if src_path.exists():
            override(rel_name, src_path)

    adapters_dir = os.environ.get("NI_ADAPTERS_DIR")
    if adapters_dir:
        sys.path.insert(0, adapters_dir)
        from direct.gv_weights import config, expand  # type: ignore

        records, spec = config()
        for j, (row, ref) in enumerate(zip(records, spec, strict=True)):
            q, o = expand(row, ref)
            fd = os.memfd_create(f"ni.gv.public.{j}", os.MFD_CLOEXEC)
            fh = os.fdopen(fd, "w+b")
            held_memfds.append(fh)
            q.tofile(fh)
            fh.flush()
            override(f"q{j}.i32", Path("/proc") / str(os.getpid()) / "fd" / str(fd))
            override(f"o{j+1}.i16", Path(o))
            del q

    # Symlink ONLY public evaluation keys produced by the separated CPU client daemon.
    # No secret key ever enters `site`.
    key_files = ["ak", "bk", "dj", "ck_c2.bank", "cj_cu7.keys", "cv/down.keys"]
    if (lab / "tmp/tk").exists():
        key_files.append("tk")
    for k in key_files:
        src = lab / "tmp" / k
        if not src.exists():
            raise FileNotFoundError(f"Public evaluation key missing in client lab: {src}")
        (site / "tmp" / k).symlink_to(src)


def release_memfds() -> None:
    for fh in held_memfds:
        fh.close()
    held_memfds.clear()


def resolve_workload(work: str, prompts_dir: Path):
    """Resolve named benchmark suite (`nic32longP128`, `ni32diverse12`, `ni128longP128`, etc.)."""
    if work.startswith("nic"):
        m = re.fullmatch(r"nic(\d+)([a-z]+\d*)(?:P(\d+))?", work)
        assert m, f"invalid compact workload spec: {work}"
        cases, _, _ = resolve_workload(m.group(2), prompts_dir)
        if m.group(3):
            cases = [c[: int(m.group(3))] for c in cases]
        return cases, int(m.group(1)), "nic"
    if work.startswith("ni"):
        m = re.fullmatch(r"ni(\d+)([a-z]+\d*)(?:P(\d+))?", work)
        assert m, f"invalid NI workload spec: {work}"
        cases, _, _ = resolve_workload(m.group(2), prompts_dir)
        if m.group(3):
            cases = [c[: int(m.group(3))] for c in cases]
        return cases, int(m.group(1)), "ni"
    if work == "diverse12":
        return [x["prefix"] for x in read_json(prompts_dir / "diverse12.json")], 32, True
    if work in ("short", "warm"):
        p = prompts_dir / "short.json"
        if p.exists():
            d = read_json(p)
            ids = d["ids"] if isinstance(d, dict) and "ids" in d else d[0]["prefix"]
            return [ids] * 3, 5, False
        raise FileNotFoundError(f"Missing short prompt file: {p}")
    if work in ("fresh", "fresh1"):
        cases = [x["prefix"] for x in read_json(prompts_dir / "fresh.json")]
        return cases[: (1 if work == "fresh1" else 2)], 36, True
    if work == "long":
        return [read_json(prompts_dir / "longchat_inputs.json")[0]["prefix"]], 511, True
    if work.startswith("long") and work[4:].isdigit():
        return [read_json(prompts_dir / "longchat_inputs.json")[0]["prefix"]], int(work[4:]), True
    if work == "home":
        return [[7778]], 1, False
    raise ValueError(f"Unknown workload: {work}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch separated non-interactive FHE inference suites.")
    ap.add_argument("run_name", help="Alphanumeric name for this run directory under $WORK_DIR/results/")
    ap.add_argument("modes", nargs="*", help="Named benchmark modes (e.g. nic32longP128 ni32fresh ni32longP128)")
    ap.add_argument("--prompts-file", type=Path, help="Custom JSON file containing list of token-ID lists or {prefix: [...]}")
    ap.add_argument("--gen", type=int, default=32, help="Autonomous generation length when using --prompts-file")
    ap.add_argument("--compact", action="store_true", help="Use compact 17-bit s_lwe output wire mode (57.2 KB/tok) with --prompts-file")
    args = ap.parse_args()

    assert args.run_name.isalnum(), f"run_name must be alphanumeric, got {args.run_name!r}"
    assert args.modes or args.prompts_file, "Pass at least one workload mode or --prompts-file"

    work_dir = Path(os.environ.get("WORK_DIR", str(REPO_ROOT / "work"))).resolve()
    bin_dir = Path(os.environ.get("BIN_DIR", str(work_dir / "bin"))).resolve()
    lib_dir = Path(os.environ.get("LIB_DIR", str(work_dir / "lib"))).resolve()
    prompts_dir = Path(os.environ.get("NI_PROMPTS_DIR", str(work_dir / "prompts"))).resolve()
    plans_dir = Path(os.environ.get("NI_PLANS_DIR", str(work_dir / "plans"))).resolve()
    tables_dir = Path(os.environ.get("NI_TABLES_DIR", str(work_dir / "tables"))).resolve()
    assets_dir = Path(os.environ.get("NI_ASSETS_DIR", str(REPO_ROOT / "assets"))).resolve()

    lab = work_dir / "lab"
    site = work_dir / "site"
    server_name = os.environ.get("NI_SERVER", "nisrvv3")
    client_name = os.environ.get("NI_CLIENT", "nicliopt")
    server_bin = bin_dir / server_name
    client_bin = bin_dir / client_name

    if not (lab / "client/control").is_socket():
        raise RuntimeError(f"Client control socket not found at {lab / 'client/control'}; run scripts/start_client.sh first")
    if not server_bin.is_file():
        raise FileNotFoundError(f"Server binary not found: {server_bin} (build with scripts/build.sh)")

    folder = work_dir / "results" / args.run_name
    folder.mkdir(parents=True, exist_ok=False)
    os.umask(0o077)

    t0 = time.monotonic()
    stage_server_site(site, lab)
    overlay_s = time.monotonic() - t0

    sock = lab / "server.sock"
    if sock.is_socket() or sock.is_symlink():
        sock.unlink()
    sock.symlink_to(site / "server.sock")

    opts = dict(DEFAULT_V3_OPTS)
    base_cfg = os.environ.get("NI_BASE_CONFIG")
    if base_cfg and Path(base_cfg).is_file():
        opts.update(read_json(Path(base_cfg)).get("extra", {}))
        opts["T1_GS"] = "0"  # High-fidelity v3 default unless explicitly overridden via NI_ENV
    for kv in filter(None, os.environ.get("NI_ENV", "").split(",")):
        k, v = kv.split("=", 1)
        opts[k] = v

    env = {k: v for k, v in os.environ.items() if not k.startswith(("HW5X_", "TRACK_", "T1", "NI_"))}
    recipe_env = os.environ.get("NI_RECIPE_ENV")
    if recipe_env and Path(recipe_env).is_file():
        env.update(read_json(Path(recipe_env)).get("env", {}))
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env.update(
        RAYON_NUM_THREADS=os.environ.get("RAYON_NUM_THREADS", "12"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RUST_BACKTRACE="1",
        TMPDIR=str(tmp_dir),
        PC_WORK_DIR=str(tmp_dir),
        NI_PLANS_DIR=str(plans_dir),
        NI_TABLES_DIR=str(tables_dir),
        NI_ASSETS_DIR=str(assets_dir),
        LD_LIBRARY_PATH=f"{lib_dir}:{existing_ld}" if existing_ld else str(lib_dir),
    )
    env.update(opts)

    mode_list = list(args.modes)
    if args.prompts_file:
        mode_list.append("custom")

    (folder / "config.json").write_text(
        json.dumps(
            dict(
                variant=server_name,
                client=client_name,
                modes=mode_list,
                ranges="fo",
                extra=opts,
                overlay_s=overlay_s,
            ),
            indent=2,
        )
        + "\n"
    )
    (folder / "env.json").write_text(
        json.dumps(
            {
                k: env[k]
                for k in sorted(env)
                if k.startswith(("HW5X_", "TRACK_", "T1", "NI_", "RAYON", "OMP", "OPENBLAS", "PERSEUS", "PC_", "CUDA"))
            },
            indent=2,
        )
        + "\n"
    )
    hash_targets = [server_bin]
    if client_bin.is_file():
        hash_targets.append(client_bin)
    if lib_dir.is_dir():
        hash_targets.extend(sorted(p for p in lib_dir.iterdir() if p.is_file()))
    (folder / "hash.json").write_text(json.dumps({p.name: sha256_file(p) for p in hash_targets}, indent=2) + "\n")
    shutil.copyfile(lab / "client/keys.json", folder / "keys.json")

    tick = time.monotonic()
    server_cmd = [
        str(server_bin),
        "--work-dir",
        str(site),
        "--plans-dir",
        str(plans_dir),
        "--tables-dir",
        str(tables_dir),
        "--assets-dir",
        str(assets_dir),
    ]
    with (folder / "server.log").open("wb") as lf:
        proc = subprocess.Popen(server_cmd, env=env, cwd=site, stdout=lf, stderr=subprocess.STDOUT)
        try:
            timeout_s = float(os.environ.get("NI_TIMEOUT", "240"))
            while not (site / "server.sock").is_socket():
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early (rc={proc.returncode}); see {folder / 'server.log'}")
                if time.monotonic() - tick > timeout_s:
                    raise TimeoutError(f"Server did not open server.sock within {timeout_s}s")
                time.sleep(0.1)
            shutil.copyfile(site / "setup.json", folder / "setup.json")
            release_memfds()
            print(f"startup {time.monotonic() - tick:.2f}s", flush=True)

            for work in mode_list:
                if work == "custom":
                    raw_cases = read_json(args.prompts_file)
                    cases = [x["prefix"] if isinstance(x, dict) else x for x in raw_cases]
                    for c in cases:
                        assert c and c[0] != 128000, "Prompt must omit leading BOS 128000 (server prepends BOS at pos 0)"
                    steps = args.gen
                    feedback = "nic" if args.compact else "ni"
                else:
                    cases, steps, feedback = resolve_workload(work, prompts_dir)

                if feedback == "ni":
                    spec = dict(name=args.run_name + work, ni=True, compact=False, gen=steps, cases=cases)
                elif feedback == "nic":
                    spec = dict(name=args.run_name + work, ni=True, compact=True, gen=steps, cases=cases)
                else:
                    spec = dict(name=args.run_name + work, steps=steps, cases=cases, feedback=feedback)

                out = folder / work
                out.mkdir()
                (out / "spec.json").write_text(json.dumps(spec) + "\n")
                start = time.monotonic()
                try:
                    summary = send_control(lab, spec)
                except Exception:
                    cl = lab / "client" / spec["name"] / "client.jsonl"
                    if cl.exists():
                        shutil.copyfile(cl, out / cl.name)
                    try:
                        proc.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        pass
                    raise
                assert summary["samples"] == len(cases) * steps, summary
                print(f"outer {time.monotonic() - start:.2f}s", flush=True)
                for fn in ("done.json", "client.jsonl"):
                    shutil.copyfile(lab / "client" / spec["name"] / fn, out / fn)
                for _ in range(500):
                    if (site / "end.json").is_file() and (site / "end.json").stat().st_size:
                        break
                    time.sleep(0.01)
                shutil.copyfile(site / "end.json", out / "server.json")
                (site / "end.json").unlink()

                if feedback in ("ni", "nic"):
                    d = json.loads((out / "done.json").read_bytes())
                    for t in d["trials"]:
                        print(
                            f"NI trial={t['trial']} compact={t.get('compact', False)} "
                            f"prompt={t['prompt_len']} gen={t['gen']} "
                            f"argmax={t['argmax_match']} compact_match={t.get('compact_match')} "
                            f"purity={t['worst_purity']:.3e} bit_err={t.get('worst_bit_err', 0.0):.4f} "
                            f"server_s={t['server_s']:.2f} gen_ms={t['gen_gpu_ms_mean']:.2f} "
                            f"vram_GB={t['vram_B_max']/1e9:.2f} up_B={t['up_B']} down_B={t['down_B']}",
                            flush=True,
                        )

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as z:
                z.connect(str(site / "server.sock"))
                z.sendall(bytes(16))
            assert proc.wait(timeout=30) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            release_memfds()
            sock.unlink(missing_ok=True)
            (site / "server.sock").unlink(missing_ok=True)
            print(f"exit {proc.returncode}", flush=True)


if __name__ == "__main__":
    main()
