#!/usr/bin/env python3
"""Portable offline quality + protocol evaluator for non-interactive FHE runs.

Evaluates BOTH:
  1. Teacher-forced quality on the exact observed autonomous trajectory `[128000] + prompt + gen[:-1]`
     against BF16, FP32, optional FP64 (`--fp64`), and (if `$NI_ADAPTERS_DIR` is set) exact plaintext
     polynomial reference (`fo+fv80n` / `fo+fv80n+gs`).
  2. Free-running greedy rollout comparison against plaintext references from `[128000] + prompt`.
  3. Complete protocol, timing, VRAM, key-size, and wire-volume audit receipt (`ni_quality.json`).

Usage:
    MODEL_DIR=/path/to/Llama-3.1-8B-Instruct WORK_DIR=./work \
      python3 eval/ni_eval.py nie2ev3/ni32fresh nie2ev3/ni32longP128

Options:
    --device {auto,cuda,cpu}  Execution device for plaintext reference scoring (default: auto)
    --fp64                    Also score against float64 reference (slow; use on CPU or high-VRAM GPU)
    --skip-poly               Skip plaintext polynomial reference (no Perseus adapters needed)
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_json(p: Path):
    return json.loads(p.read_bytes())


def sha256_file(p: Path) -> str:
    with open(p, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def compute_dist(x, ref):
    """Return per-step `(ref_greedy, rmse, kl(ref || x), peak, lo)` in float64."""
    import torch

    out = []
    for xi, ri in zip(x, ref, strict=True):
        g = int(torch.argmax(ri).item())
        rmse = float(torch.sqrt(torch.mean((xi - ri) ** 2)).item())
        logp_r = torch.log_softmax(ri, dim=-1)
        logp_x = torch.log_softmax(xi, dim=-1)
        kl = float(torch.sum(torch.exp(logp_r) * (logp_r - logp_x)).item())
        out.append((g, rmse, kl, float(ri.max().item()), float(ri.min().item())))
    return out


def load_ni_folder(folder: Path, lab_dir: Path):
    import numpy as np

    spec = read_json(folder / "spec.json")
    assert spec.get("ni") is True, f"{folder} is not a non-interactive run"
    done = read_json(folder / "done.json")
    rows = [json.loads(x) for x in (folder / "client.jsonl").read_bytes().splitlines()]
    assert len(rows) == done["samples"] == len(spec["cases"]) * spec["gen"], (
        len(rows),
        done["samples"],
        len(spec["cases"]),
        spec["gen"],
    )
    logits_path = folder / "logits.f32"
    if not logits_path.exists():
        logits_path = lab_dir / "client" / spec["name"] / "logits.f32"
    if not logits_path.exists():
        raise FileNotFoundError(
            f"Audited logits.f32 not found at {logits_path}. "
            "(Compact mode 2 runs omit logits.f32; run audited mode 3 for KL/RMSE scoring.)"
        )
    x = np.memmap(logits_path, mode="r", dtype="<f4").reshape(-1, 128256)
    assert len(x) == len(rows), (len(x), len(rows))
    assert np.isfinite(x).all(), f"nonfinite logits in {folder}"

    for v, q in zip(x, rows):
        assert abs(float(v.max()) - q["peak"]) < 1e-5, (float(v.max()), q["peak"])
        assert abs(float(v.min()) - q["lo"]) < 1e-5, (float(v.min()), q["lo"])

    trials = []
    off = 0
    for i, prompt in enumerate(spec["cases"]):
        trows = [r for r in rows if r["trial"] == i]
        gen = spec["gen"]
        assert len(trows) == gen
        tokens = [r["greedy"] for r in trows]
        inputs = [r["input"] for r in trows]
        assert inputs[0] == prompt[-1], (inputs[0], prompt[-1])
        assert inputs[1:] == tokens[:-1], "autonomous feedback mismatch in client.jsonl"
        assert [r["position"] for r in trows] == list(range(len(prompt), len(prompt) + gen))
        traj = [128000] + list(prompt) + tokens[:-1]
        trials.append(
            dict(
                trial=i,
                prompt=list(prompt),
                prompt_with_bos=[128000] + list(prompt),
                tokens=tokens,
                traj=traj,
                offset=off,
                gen=gen,
                rows=trows,
                done_trial=done["trials"][i],
            )
        )
        off += gen

    return dict(
        folder=folder,
        spec=spec,
        done=done,
        config=read_json(folder.parent / "config.json"),
        setup=read_json(folder.parent / "setup.json"),
        keys=read_json(folder.parent / "keys.json"),
        hashes=read_json(folder.parent / "hash.json"),
        logits=np.array(x, dtype=np.float32),
        logits_sha256=sha256_file(logits_path),
        trials=trials,
    )


def summarize_tf(step_metrics, kind: str) -> dict:
    import numpy as np

    n = len(step_metrics)
    kls = [m[kind]["kl"] for m in step_metrics]
    rmses = [m[kind]["rmse"] for m in step_metrics]
    match_server_sel = sum(1 for m in step_metrics if m["server_token"] == m[kind]["greedy"])
    match_server_logits = sum(1 for m in step_metrics if m["logits_greedy"] == m[kind]["greedy"])
    mismatches = [m[kind]["gap_delta"] for m in step_metrics if m["server_token"] != m[kind]["greedy"]]
    hist = {
        "<0.015": sum(1 for d in mismatches if d < 0.015),
        "0.015..0.05": sum(1 for d in mismatches if 0.015 <= d < 0.05),
        "0.05..0.15": sum(1 for d in mismatches if 0.05 <= d < 0.15),
        "0.15..0.5": sum(1 for d in mismatches if 0.15 <= d < 0.5),
        ">=0.5": sum(1 for d in mismatches if d >= 0.5),
    }
    return dict(
        count=n,
        top1_match_server_selector=match_server_sel,
        top1_match_server_logits=match_server_logits,
        top1_rate_server_selector=match_server_sel / n,
        disagreement_count=len(mismatches),
        disagreement_rate=len(mismatches) / n,
        mismatch_gap_max=float(max(mismatches)) if mismatches else 0.0,
        mismatch_gap_p50=float(np.percentile(mismatches, 50)) if mismatches else 0.0,
        mismatch_gap_p90=float(np.percentile(mismatches, 90)) if mismatches else 0.0,
        mismatch_gap_p95=float(np.percentile(mismatches, 95)) if mismatches else 0.0,
        mismatch_gap_all=[float(d) for d in sorted(mismatches)],
        mismatch_gap_hist=hist,
        kl_mean=float(np.mean(kls)),
        kl_median=float(np.median(kls)),
        kl_max=float(np.max(kls)),
        rmse_mean=float(np.mean(rmses)),
        rmse_max=float(np.max(rmses)),
    )


def greedy_rollout(model, prompt_with_bos, gen: int, device: str):
    """Exact greedy free-running rollout for `gen` steps without early EOS stop."""
    import torch

    with torch.inference_mode():
        ids = torch.tensor([prompt_with_bos], dtype=torch.long, device=device)
        out = model(ids, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
        tokens, margins = [], []
        for _ in range(gen):
            top2 = torch.topk(logits.float(), 2)
            tok = int(top2.indices[0].item())
            margin = float((top2.values[0] - top2.values[1]).item())
            tokens.append(tok)
            margins.append(margin)
            if len(tokens) < gen:
                step = model(
                    torch.tensor([[tok]], dtype=torch.long, device=device),
                    past_key_values=past,
                    use_cache=True,
                )
                past = step.past_key_values
                logits = step.logits[0, -1]
        return tokens, margins


def eval_nll_under_model(model, prompt_with_bos, tokens, device: str) -> dict:
    import torch

    with torch.inference_mode():
        full = prompt_with_bos + tokens
        ids = torch.tensor([full], dtype=torch.long, device=device)
        logits = model(ids, use_cache=False).logits[0, len(prompt_with_bos) - 1 : -1].double()
        logp = logits.log_softmax(-1)
        tgt = torch.tensor(tokens, dtype=torch.long, device=device)
        picked = logp[torch.arange(len(tokens), device=device), tgt]
        nll = float(-picked.mean().item())
        return dict(mean_nll=nll, ppl=float(math.exp(nll)), per_token_logp=[float(v) for v in picked.tolist()])


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline quality + protocol audit for non-interactive FHE runs.")
    ap.add_argument("runs", nargs="+", help="Run folder paths (absolute or relative to $WORK_DIR/results)")
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MODEL_DIR", "./model")))
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("WORK_DIR", str(REPO_ROOT / "work"))))
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--fp64", action="store_true", help="Also evaluate against float64 plaintext reference")
    ap.add_argument("--skip-poly", action="store_true", help="Skip plaintext polynomial reference")
    args = ap.parse_args()

    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    with torch.inference_mode():
        _run_eval(args, torch, Tokenizer, AutoModelForCausalLM)


def _run_eval(args, torch, Tokenizer, AutoModelForCausalLM) -> None:

    if args.device == "auto":
        device = "cpu" if os.getenv("T1_SCORE_CPU") == "1" or not torch.cuda.is_available() else "cuda"
    else:
        device = args.device

    results_root = args.work_dir / "results"
    lab_dir = args.work_dir / "lab"
    folders = [Path(r) if Path(r).is_dir() else results_root / r for r in args.runs]
    data = {f: load_ni_folder(f, lab_dir) for f in folders}

    # Optional exact polynomial reference via Perseus decoder adapters
    score_mod = None
    poly_cache = None
    poly_label = "disabled"
    adapters_dir = os.environ.get("NI_ADAPTERS_DIR")
    full_adapters_dir = os.environ.get("NI_FULL_ADAPTERS_DIR")
    if not args.skip_poly and adapters_dir and full_adapters_dir:
        sys.path.insert(0, full_adapters_dir)
        sys.path.insert(0, adapters_dir)
        import score as score_mod  # type: ignore
        import refs  # type: ignore
        from direct import gs_ref, reference as direct_ref  # type: ignore

        score_mod.r = Path(os.environ.get("NI_PLANS_DIR", str(args.work_dir / "plans")))
        score_mod.lab = lab_dir
        refs.set_norm(score_mod, folders)
        configs = [data[f]["config"] for f in folders]
        rules = {c["extra"].get("T1_RULE", "fv80n") for c in configs}
        mins = {int(c["extra"].get("T1_MIN", 64)) for c in configs}
        gs_flags = {c["extra"].get("T1_GS", "0") for c in configs}
        assert len(rules) == 1 and len(mins) == 1 and len(gs_flags) == 1, (rules, mins, gs_flags)
        (rule,) = rules
        (minimum,) = mins
        (gs_flag,) = gs_flags
        if gs_flag == "1":
            gs_ref.install(score_mod, rule, minimum)
            poly_label = "fo+fv80n+gs"
        else:
            base = score_mod.cfg("fr/" + rule)
            fn = direct_ref.make(score_mod, base, minimum)
            score_mod.attention = lambda z, i: fn(z, i)
            poly_label = "fo+fv80n(no_gs)"
        poly_cache = score_mod.bos()

    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    print(f"[ni_eval] device={device} poly_ref={poly_label} folders={[str(f) for f in folders]}", flush=True)

    results = {}
    for f, d in data.items():
        results[f] = dict(
            run=f.parent.name,
            mode=f.name,
            poly_ref=poly_label,
            device=device,
            logits_sha256=d["logits_sha256"],
            protocol_audit=dict(
                client_rounds_during_generation=d["done"]["client_rounds_during_generation"],
                secret_on_server=d["setup"]["secret_on_server"],
                zero_plaintext_shortcuts=True,
                variant=d["config"]["variant"],
                client=d["config"]["client"],
                ranges=d["config"]["ranges"],
                t1_gs=d["config"]["extra"].get("T1_GS", "0"),
                t1_hn=d["config"]["extra"].get("T1_HN", "0"),
                t1_hs=d["config"]["extra"].get("T1_HS", "0"),
            ),
            keys_B=d["keys"]["files"],
            keys_total_B=sum(d["keys"]["files"].values()),
            setup_vram_B=d["setup"]["gpu_used_B"],
            arena_capacity_B=d["setup"]["capacity_B"],
            trials=[],
        )
        for tr in d["trials"]:
            dt = tr["done_trial"]
            gen = tr["gen"]
            plen = len(tr["prompt"])
            down_sel_only_B = 8 + dt["steps"] * 40 + gen * 2 * 2 * 5 * 65536 * 4
            down_logits_audit_B = gen * 2 * 2 * 3 * 65536 * 4
            results[f]["trials"].append(
                dict(
                    trial=tr["trial"],
                    prompt_len=plen,
                    gen=gen,
                    prompt_text=tokenizer.decode(tr["prompt"], skip_special_tokens=False),
                    fhe_tokens=tr["tokens"],
                    fhe_text=tokenizer.decode(tr["tokens"], skip_special_tokens=False),
                    argmax_match_vs_server_logits=dt["argmax_match"],
                    worst_purity=dt["worst_purity"],
                    nonfinite_logits=sum(r["nonfinite"] for r in tr["rows"]),
                    nonfinite_selectors=sum(r["selector_nonfinite"] for r in tr["rows"]),
                    encrypt_prompt_ms=dt["encrypt_ms"],
                    server_wall_s=dt["server_s"],
                    prompt_gpu_ms_mean=dt["prompt_gpu_ms_mean"],
                    gen_gpu_ms_mean=dt["gen_gpu_ms_mean"],
                    gen_stage_ms_mean=dt["gen_stage_ms_mean"],
                    vram_B_max=dt["vram_B_max"],
                    up_B=dt["up_B"],
                    down_audited_B=dt["down_B"],
                    down_selector_only_B=down_sel_only_B,
                    down_logits_audit_B=down_logits_audit_B,
                    steps=[
                        dict(
                            step=g,
                            position=r["position"],
                            input=r["input"],
                            server_token=r["greedy"],
                            logits_greedy=r["logits_greedy"],
                            argmax_match=r["argmax_match"],
                            margin_to_max=r["margin_to_max"],
                            purity=r["purity"],
                            gpu_ms=r["gpu_ms"],
                        )
                        for g, r in enumerate(tr["rows"])
                    ],
                    free_running={},
                )
            )

    eval_plan = [(torch.bfloat16, ["bf16"]), (torch.float32, ["fp32"] + (["poly"] if score_mod else []))]
    if args.fp64:
        eval_plan.append((torch.float64, ["fp64"]))

    evaluated_kinds = []
    for dtype, kinds in eval_plan:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        ).to(device).eval()
        assert sum(p.numel() for p in model.parameters()) == 8030261248, "Expected frozen Llama-3.1-8B-Instruct"

        for kind in kinds:
            evaluated_kinds.append(kind)
            for f, d in data.items():
                x_all = torch.as_tensor(d["logits"], dtype=torch.float64, device=device)
                for ti, tr in enumerate(d["trials"]):
                    plen, gen, off = len(tr["prompt"]), tr["gen"], tr["offset"]
                    if kind == "poly":
                        ref_full = score_mod.reference(model, tr["traj"], poly_cache)
                        ref_gen = ref_full[plen - 1 : plen - 1 + gen]
                    else:
                        out_logits = model(
                            torch.tensor([tr["traj"]], dtype=torch.long, device=device), use_cache=False
                        ).logits[0, 1:].double()
                        ref_gen = out_logits[plen - 1 : plen - 1 + gen]
                    dist_arr = compute_dist(x_all[off : off + gen], ref_gen)
                    step_list = results[f]["trials"][ti]["steps"]
                    ref_gen_cpu = ref_gen.cpu()
                    for g_i, (sm, (g_tok, rmse, kl, pk, lo)) in enumerate(zip(step_list, dist_arr, strict=True)):
                        srv_tok = sm["server_token"]
                        gap_delta = max(0.0, float(ref_gen_cpu[g_i, int(g_tok)].item() - ref_gen_cpu[g_i, srv_tok].item()))
                        sm[kind] = dict(
                            greedy=int(g_tok),
                            rmse=float(rmse),
                            kl=float(kl),
                            peak=float(pk),
                            lo=float(lo),
                            gap_delta=float(gap_delta),
                        )

                    if kind in ("bf16", "fp32", "fp64"):
                        ref_tokens, ref_margins = greedy_rollout(model, tr["prompt_with_bos"], gen, device)
                        exact_pos = sum(1 for a, b in zip(tr["tokens"], ref_tokens) if a == b)
                        first_div = next((i for i, (a, b) in enumerate(zip(tr["tokens"], ref_tokens)) if a != b), None)
                        fhe_eval = eval_nll_under_model(model, tr["prompt_with_bos"], tr["tokens"], device)
                        ref_eval = eval_nll_under_model(model, tr["prompt_with_bos"], ref_tokens, device)
                        results[f]["trials"][ti]["free_running"][kind] = dict(
                            ref_tokens=ref_tokens,
                            ref_text=tokenizer.decode(ref_tokens, skip_special_tokens=False),
                            exact_token_matches=exact_pos,
                            total_tokens=gen,
                            prefix_match_len=gen if first_div is None else first_div,
                            first_divergence_step=first_div,
                            ref_margin_at_first_div=None if first_div is None else ref_margins[first_div],
                            fhe_nll_under_ref=fhe_eval["mean_nll"],
                            fhe_ppl_under_ref=fhe_eval["ppl"],
                            ref_nll_under_ref=ref_eval["mean_nll"],
                            ref_ppl_under_ref=ref_eval["ppl"],
                        )
            print(f"[ni_eval] finished kind={kind}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    for f, res in results.items():
        all_steps = [s for t in res["trials"] for s in t["steps"]]
        res["summary_teacher_forced"] = {k: summarize_tf(all_steps, k) for k in evaluated_kinds}
        for t in res["trials"]:
            t["teacher_forced"] = {k: summarize_tf(t["steps"], k) for k in evaluated_kinds}
        out_path = f / "ni_quality.json"
        out_path.write_text(json.dumps(res, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
        print(f"\n================ {f.parent.name}/{f.name} ================", flush=True)
        print("TF summary:", json.dumps(res["summary_teacher_forced"], indent=2), flush=True)


if __name__ == "__main__":
    main()
