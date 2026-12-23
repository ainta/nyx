#!/usr/bin/env python3
"""Deterministic Hugging Face Llama-3.1-8B-Instruct -> FHE runtime table exporter.

Generates the COMPLETE public runtime directory layout expected by `nisrvv3`,
`nicliopt`, and `eval/run_suite.py` directly from a user's local
Hugging Face `Meta-Llama-3.1-8B-Instruct` checkpoint + the weight-free
polynomial/schedule plans bundled in `assets/plans/`:

  <out_dir>/
    plans/              <- NI_PLANS_DIR (copied from assets/plans/)
    tables/             <- NI_TABLES_DIR: gg/{full.f64,static.c128}, gv/{query.f64,bos.c128}
    edges/              <- NI_EDGES_DIR: plan.json, first.i128 (via hostplan binary)
    stage_base/         <- NI_STAGE_BASE:
      results/{ee,eh,em}/  gprogram.json, tables_{0..30}.json, h31mask.json, p31.json
      tmp/ee/              d{0..31}.i32, g{0,1g,2..31}.i32, q{0..31}.i32, qfront.i32,
                           o{0..31}.i16, m{0..31}.map, qfront.map,
                           embed.i32, normed.i32, head.i32,
                           embank.ntt, embank.txt, h31masks.c128,
                           bos.c64, sign.f64, extra.json

Note: Because `q0..q30.i32` and `o1..o31.i16` are written directly in their final
GV-scaled form and `gprogram.json`/`m0.map`/`m1.map` include the FO overlay,
`NI_FO_OVERLAY` and `NI_ADAPTERS_DIR` are NOT required at runtime when using
this exporter's output.

Usage:
  python3 export/export_llama31.py \
      --model-dir /path/to/Meta-Llama-3.1-8B-Instruct \
      --out-dir ./work/exported \
      --bin-dir ./work/bin \
      [--plans-src ./assets/plans] \
      [--workers 8] [--threads 4] [--stage all|plans|bos|edges|interior|masks|tables|hostplan]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from fhe_math import (
    D,
    D_SLOT_DX,
    D_SLOT_GV,
    G_SLOT,
    H_SLOT,
    N,
    S,
    T_SLOT,
    UNIT_DX,
    Orbits,
    cf_gu_table,
    constants,
    down_proj_table,
    dx_o_table,
    ec_phase_weights,
    evaluate,
    gv_o_table,
    gv_qkv_weights,
    invert,
    offset_kl,
    place_bos,
    prepare_kv_dx,
    primitive_2n_root,
    qkv_coeff_table,
    rot,
    shift_coeff,
)

BOS_TOKEN_ID = 128000
EC_GAIN = np.array([0.125] * 5 + [0.5], dtype=np.float64)


def read_json(p: Path):
    return json.loads(p.read_bytes())


class HFWeights:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map = read_json(idx_path)["weight_map"]
            self.single_file = None
        else:
            single = model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}"
                )
            self.weight_map = None
            self.single_file = single

    def load(self, name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        shard = self.model_dir / self.weight_map[name] if self.weight_map else self.single_file
        with safe_open(shard, framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
        return t.to(dtype) if dtype is not None else t

    def qkv_matrix(self, layer: int) -> np.ndarray:
        rms = self.load(f"model.layers.{layer}.input_layernorm.weight", torch.float64).numpy()
        parts = [
            self.load(f"model.layers.{layer}.self_attn.{k}_proj.weight", torch.float64).numpy() * rms
            for k in ("q", "k", "v")
        ]
        return np.concatenate(parts, axis=0)

    def o_matrix(self, layer: int) -> np.ndarray:
        return self.load(f"model.layers.{layer}.self_attn.o_proj.weight", torch.float64).numpy()

    def gu_matrix(self, layer: int, c: float, gr: float, ur: float = 2.0, trial: float = 8.0) -> torch.Tensor:
        gain = self.load(f"model.layers.{layer}.post_attention_layernorm.weight", torch.float64)
        a_gate = 1.0 / (c * trial * gr)
        a_up = 1.0 / (c * trial * ur)
        g = self.load(f"model.layers.{layer}.mlp.gate_proj.weight", torch.float64) * gain * a_gate
        u = self.load(f"model.layers.{layer}.mlp.up_proj.weight", torch.float64) * gain * a_up
        return torch.cat([g, u], dim=0)

    def down_matrix(self, layer: int) -> np.ndarray:
        return self.load(f"model.layers.{layer}.mlp.down_proj.weight", torch.float64).numpy()


def load_guarded_gates(calib: Path) -> dict:
    old = read_json(calib / "weighted31_circuit.json")["content"]
    g = read_json(calib / "g30x16.json")["layers"]
    for i in range(31):
        u = g[i]
        assert u["deg"] == 30 and u["zero"] == []
        coeff = [0.0] * 31
        coeff[::2] = [x / 4.0 for x in u["c"]]
        coeff[1] = u["B"] / 8.0
        old[f"{i}gate"] = dict(c=coeff, scale=u["B"], zero=u["zero"])
    return old


def compute_rope_512(model_dir: Path) -> np.ndarray:
    """Compute exact 512 x 64 complex128 Llama-3.1 RoPE table from config.json (zero weights)."""
    import transformers
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    cfg = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    ro = LlamaRotaryEmbedding(config=cfg)
    cos, sin = ro(torch.zeros((1, 512, 128), dtype=torch.bfloat16), torch.arange(512)[None, :])
    return cos[0, :, :64].double().numpy() + 1j * sin[0, :, :64].double().numpy()


# ---- Stage 1: Copy static weight-free plan JSONs ----

def export_plans(plans_src: Path, out_dir: Path) -> None:
    print("[export:plans] Staging model-independent plan JSONs...", flush=True)
    plans_dst = out_dir / "plans"
    (plans_dst / "fv80n").mkdir(parents=True, exist_ok=True)
    for rel in [
        "gm.json", "share.json", "gs.json", "gs_share.json",
        "gi.json", "hs.json", "tail16.json", "fv80n/ft_joint.json",
    ]:
        shutil.copyfile(plans_src / rel, plans_dst / rel)

    sb = out_dir / "stage_base"
    for sub in ("results/ee", "results/eh", "results/em", "tmp/ee"):
        (sb / sub).mkdir(parents=True, exist_ok=True)

    shutil.copyfile(plans_src / "results/ee/gprogram.json", sb / "results/ee/gprogram.json")
    shutil.copyfile(plans_src / "results/eh/h31mask.json", sb / "results/eh/h31mask.json")
    shutil.copyfile(plans_src / "results/em/p31.json", sb / "results/em/p31.json")
    shutil.copyfile(plans_src / "extra.json", sb / "tmp/ee/extra.json")

    edges_dir = out_dir / "edges"
    edges_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(plans_src / "edges_plan.json", edges_dir / "plan.json")


# ---- Stage 2: BOS KV cache (single 1-token causal forward pass of BOS 128000) ----

@torch.inference_mode()
def export_bos(model_dir: Path, weights: HFWeights, out_dir: Path) -> np.ndarray:
    """Compute public BOS K/V cache across all 32 layers (`tmp/ee/bos.c64`, 128 MiB).

    Because Llama-3.1-8B-Instruct is strictly causal, position 0 (BOS token 128000)
    depends ONLY on the frozen weights and BOS=128000 — zero external prompts or datasets.
    """
    t0 = time.monotonic()
    print("[export:bos] Computing 32-layer public BOS (token 128000) KV states on CPU...", flush=True)
    import transformers
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            local_files_only=True,
            device_map={"": "cpu"},
            attn_implementation="sdpa",
        )
        .eval()
        .model
    )
    bos_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def make_hook():
        def kv_hook(mod, _args, kw):
            idx = mod.layer_idx
            h = kw["hidden_states"]
            k = mod.k_proj(h).view(1, 1, 8, 128).transpose(1, 2)
            v = mod.v_proj(h).view(1, 1, 8, 128)
            k, _ = apply_rotary_pos_emb(k, k, *kw["position_embeddings"])
            bos_kv[idx] = (k[0, :, 0].double().numpy(), v[0, 0].double().numpy())
        return kv_hook

    handles = []
    for i, layer in enumerate(model.layers):
        if i >= 1:
            handles.append(layer.self_attn.register_forward_pre_hook(make_hook(), with_kwargs=True))

    model(input_ids=torch.tensor([[BOS_TOKEN_ID]], dtype=torch.long), use_cache=False)
    for hnd in handles:
        hnd.remove()
    del model
    gc.collect()

    ee = out_dir / "stage_base/tmp/ee"
    ee.mkdir(parents=True, exist_ok=True)
    bos_path = ee / "bos.c64"
    with bos_path.open("wb") as f:
        # Layers 1..31 (matching em/reference.py `embos.c64` order)
        for idx in range(1, 32):
            K = np.zeros((512, 8, 128), dtype=np.float64)
            V = np.zeros((512, 8, 128), dtype=np.float64)
            K[0], V[0] = bos_kv[idx]
            a, b = prepare_kv_dx(K, V, 4)
            np.asarray([*a, *b], "<c8").tofile(f)
        # Layer 0 appended last (matching adapters/t1full/pre.py exact BF16 RMSNorm formula)
        tok = weights.load("model.embed_tokens.weight")[BOS_TOKEN_ID]
        y = (tok.float() * torch.rsqrt(tok.float().square().mean() + 1e-5)).bfloat16() * weights.load(
            "model.layers.0.input_layernorm.weight"
        )
        kv0 = []
        for name in ("k", "v"):
            u = torch.zeros((512, 8, 128), dtype=torch.float64)
            proj = weights.load(f"model.layers.0.self_attn.{name}_proj.weight")
            u[0] = (y @ proj.T).reshape(8, 128)
            kv0.append(u.numpy())
        a0, b0 = prepare_kv_dx(*kv0, 4)
        np.asarray([*a0, *b0], "<c8").tofile(f)

    assert bos_path.stat().st_size == 32 * 16 * S * 8
    print(f"[export:bos] Wrote {bos_path} ({bos_path.stat().st_size:,} B) in {time.monotonic() - t0:.1f}s", flush=True)
    return compute_rope_512(model_dir)


# ---- Stage 3: Front & final edges (embed, normed, head, d31, g31, q31, qfront, o0, sign.f64) ----

def export_edges(weights: HFWeights, calib: Path, out_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    print("[export:edges] Packing embed.i32, normed.i32, head.i32 + layer 0/31 edge tables...", flush=True)
    ee = out_dir / "stage_base/tmp/ee"
    ee.mkdir(parents=True, exist_ok=True)

    preset = read_json(calib / "preset.json")
    maps = read_json(calib / "cy_norm.json")["later"]
    circ = read_json(calib / "weighted31_circuit.json")["content"]
    ed_scale = read_json(calib / "ed_tables.json")["scale"]
    p31_gain = read_json(out_dir / "stage_base/results/em/p31.json")["native"]["gain"]

    # 3a. sign.f64 (32768 float64 = 256 KiB)
    slot = np.arange(S)
    np.where((slot - 1) % S < S // 2, 4.0 / p31_gain, -4.0 / p31_gain).astype("<f8").tofile(ee / "sign.f64")

    # 3b. embed.i32, normed.i32, head.i32 (3 x 2.0 GiB)
    E = weights.load("model.embed_tokens.weight")
    T = weights.load("lm_head.weight")
    G = weights.load("model.norm.weight")
    rms = (E.float().square().mean(1) + 1e-5).sqrt()
    gain = np.pad((maps[0]["scale"] / rms).numpy().astype("<f4"), (0, 131072 - E.shape[0]))

    s2 = preset["scales"][2]
    emb_scale = s2 * preset["q"][3] * preset["q"][4] / (2 ** 43) / 256.0
    constants(S)
    j = np.arange(S)
    B = 64

    def pack_edge_matrix(label: str, mat_f32: np.ndarray) -> None:
        t1 = time.monotonic()
        head = label == "head"
        src = mat_f32.reshape(4, S, D)
        dst = np.memmap(ee / f"{label}.i32", "<i4", "w+", shape=(2, D, 2 * S))
        m = float(2 ** 30) if head else emb_scale

        def group(index: int) -> float:
            pg, d0 = divmod(index, D // 8)
            d0 *= 8
            g = d0 - d0 % B
            token = (j - g) % S if head else (j[None, :] + np.arange(d0 - g, d0 - g + 8)[:, None]) % S
            feat = (j[None, :] + np.arange(d0 - g, d0 - g + 8)[:, None]) % D if head else (j - g) % D
            z = src[2 * pg, token, feat].astype(np.float64) + (1j if head else -1j) * src[
                2 * pg + 1, token, feat
            ].astype(np.float64)
            if label == "normed":
                z.real *= gain[2 * pg * S + token]
                z.imag *= gain[(2 * pg + 1) * S + token]
            raw = np.rint(invert(z) * m)
            mx = float(np.max(np.abs(raw)))
            assert mx < 2 ** 31, f"{label} overflow: {mx}"
            dst[pg, d0 : d0 + 8] = raw
            return mx

        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            peak = max(ex.map(group, range(2 * D // 8)))
        dst.flush()
        del dst
        print(f"  {label}.i32 peak={peak:.0f} ({time.monotonic() - t1:.1f}s)", flush=True)

    # Materialize padded [131072, 4096] FP32 buffers one at a time (~2 GiB peak RAM)
    emb_f32 = np.zeros((131072, D), dtype=np.float32)
    emb_f32[: E.shape[0]] = E.float().numpy()
    del E
    pack_edge_matrix("embed", emb_f32)
    pack_edge_matrix("normed", emb_f32)
    del emb_f32
    gc.collect()

    head_f32 = np.zeros((131072, D), dtype=np.float32)
    Gf = G.float()
    for b0 in range(0, T.shape[0], 4096):
        head_f32[b0 : b0 + 4096] = (T[b0 : b0 + 4096].float() * Gf).numpy()
    del T, G, Gf
    pack_edge_matrix("head", head_f32)
    del head_f32
    gc.collect()

    # 3c. Edge layer 31 GU, D, Q31 + layer 0 Qfront, O0
    op_gu = Orbits(D, 1, 8)
    op_qkv = Orbits(D, 1, 2)

    cfg31 = maps[63]
    gu31 = weights.gu_matrix(31, c=math.sqrt(cfg31["alpha"] / 8.0) / 64.0, gr=circ["31gate"]["scale"])
    g31 = cf_gu_table(op_gu, gu31, 16)
    g31.tofile(ee / "g31.i32")
    del gu31, g31

    d31 = down_proj_table(weights.down_matrix(31), 26)
    assert np.max(np.abs(d31)) < 32768
    d31.tofile(ee / "d31.i32")
    del d31

    # qfront.i32 (layer 0 QKV via EC phase) and q31.i32 (identity shift into final norm)
    for site, fname in [(0, "qfront.i32"), (64, "q31.i32")]:
        c = math.sqrt(maps[site]["alpha"] / 8.0) / 64.0
        if site == 0:
            W = ec_phase_weights(weights.qkv_matrix(0), EC_GAIN) / (8.0 * c)
        else:
            W = np.tile(np.roll(np.eye(D, dtype=np.float64), -1, axis=0), (2, 1)) / (8.0 * c)
        q = qkv_coeff_table(op_qkv, W, 16)
        q.tofile(ee / fname)
        del W, q

    o0, amp0 = dx_o_table(weights.o_matrix(0), ed_scale)
    assert amp0 == 1
    o0.tofile(ee / "o0.i16")
    del o0
    print(f"[export:edges] Done in {time.monotonic() - t0:.1f}s", flush=True)


# ---- Stage 4: 31 interior layers (d0..30, g0/g1g/g2..30, GV q0..30, GV o1..31, tables_0..30.json) ----

def export_interior(weights: HFWeights, calib: Path, out_dir: Path) -> None:
    """Export all 31 interior cuts (layers 0..30) directly in final GV+guarded form."""
    t0 = time.monotonic()
    print("[export:interior] Exporting 31 interior layer tables (GU, D, GV QKV, GV O)...", flush=True)
    ee = out_dir / "stage_base/tmp/ee"
    res_ee = out_dir / "stage_base/results/ee"
    ee.mkdir(parents=True, exist_ok=True)
    res_ee.mkdir(parents=True, exist_ok=True)

    maps = read_json(calib / "cy_norm.json")["later"]
    gates = load_guarded_gates(calib)
    ed_scale = read_json(calib / "ed_tables.json")["scale"]

    op_gu = Orbits(D, 1, 8)
    op_qkv = Orbits(D, 1, 2)

    for i in range(31):
        ti = time.monotonic()
        # MLP Gate+Up (note: layer 1 uses guarded scale=16 and filename `g1g.i32`)
        cfg_m = maps[2 * i + 1]
        c_m = math.sqrt(cfg_m["alpha"] / 8.0) / 64.0
        gr = gates[f"{i}gate"]["scale"]
        if i == 1:
            assert gr == 16
        gu_w = weights.gu_matrix(i, c=c_m, gr=gr)
        gu_tab = cf_gu_table(op_gu, gu_w, 16)
        assert np.max(np.abs(gu_tab)) < (1 << 25)
        g_name = "g1g.i32" if i == 1 else f"g{i}.i32"
        gu_tab.tofile(ee / g_name)
        del gu_w, gu_tab

        # MLP Down
        d_tab = down_proj_table(weights.down_matrix(i), 26)
        assert np.max(np.abs(d_tab)) < 32768
        d_tab.tofile(ee / f"d{i}.i32")
        del d_tab

        # Attention QKV (next layer i+1) in final GV layout (no int16+exception compression needed)
        cfg_a = maps[2 * i + 2]
        c_a = math.sqrt(cfg_a["alpha"] / 8.0) / 64.0
        W_qkv = gv_qkv_weights(weights.qkv_matrix(i + 1), gk=0.125, gv=0.25) / c_a
        q_tab = qkv_coeff_table(op_qkv, W_qkv, 16)
        assert np.max(np.abs(q_tab)) < (1 << 25)
        q_tab.tofile(ee / f"q{i}.i32")
        del W_qkv, q_tab

        # Attention O (next layer i+1) in final GV direct-dense int16 layout
        o_tab, amp = gv_o_table(weights.o_matrix(i + 1), ed_scale)
        assert amp == 1
        o_tab.tofile(ee / f"o{i + 1}.i16")
        del o_tab

        # Minimal tables_{i}.json read by nisrvv3 (checks layer index and o.amp == 1)
        (res_ee / f"tables_{i}.json").write_text(
            json.dumps({"layer": i, "o": {"amp": amp}}) + "\n"
        )
        print(f"  layer {i:2d}/30 done ({time.monotonic() - ti:.1f}s)", flush=True)
        gc.collect()

    print(f"[export:interior] All 31 layers exported in {time.monotonic() - t0:.1f}s", flush=True)


# ---- Stage 5: Masks, .map NTT files, h31masks.c128, and embank.{txt,ntt} ----

def export_masks_and_maps(
    calib: Path,
    out_dir: Path,
    rope_512: np.ndarray,
    convert_maps_bin: Path,
    ntt_embank_bin: Path,
) -> None:
    """Generate m{0..31}.map (with FO headers on m0/m1), qfront.map, h31masks.c128, embank.ntt."""
    t0 = time.monotonic()
    print("[export:masks] Generating m0..31.map, qfront.map, h31masks.c128, embank.ntt...", flush=True)
    ee = out_dir / "stage_base/tmp/ee"
    ee.mkdir(parents=True, exist_ok=True)

    preset = read_json(calib / "preset.json")
    target = read_json(calib / "native_input.json")["scales"]["7"]
    maps = read_json(calib / "cy_norm.json")["later"]
    d_scale = read_json(calib / "cn_v26.json")["layers"]["3"]["mask_scale"]
    fo_headers = read_json(calib / "fo_patch.json")["headers"]
    ea_prog = read_json(calib / "ea_program.json")
    ea_rule = read_json(calib / f"{ea_prog['name']}.json")
    eh_p31 = read_json(calib / "eh_p31.json")
    eh_rule = read_json(calib / f"{eh_p31['name']}.json")
    em_p31 = read_json(out_dir / "stage_base/results/em/p31.json")
    em_rule = read_json(calib / "em104r31.json")
    eh_mask_meta = read_json(out_dir / "stage_base/results/eh/h31mask.json")

    unit = 1.0 / 128.0
    s1, s2 = preset["scales"][1:3]
    R_q2 = preset["q"][2]
    z = np.arange(S)
    pt = invert(1.0 + 1j * np.where(z % 4096 < 2048, 1.0, -1.0))
    d_vec = np.zeros(S, dtype=np.complex128)
    d_vec[:8192] = 2.0 + 2.0j
    d_vec[8192:16384] = 2.0 - 2.0j
    d_inv = invert(d_vec)

    def norm_hdr(n: dict) -> tuple[int, int]:
        beta = n["beta"] + n["alpha"] * 1e-5 / (n["scale"] ** 2)
        M = target["delta"] * n["alpha"] / (16 * 4096 * (unit ** 2) * (n["scale"] ** 2) * s1)
        eta = round(M) / M
        bias = round(target["delta"] * beta * eta / 16.0)
        return round(M), bias

    def qscale(n: dict) -> float:
        return target["delta"] * R_q2 / (s2 * (2 ** 16)) * math.sqrt(n["alpha"] / 8.0) / 64.0 * 128.0 / n["scale"]

    # 5a. Write m0..30.bin, m31.bin, qfront.bin -> run convert_maps -> apply FO header patch on m0, m1
    for i in range(31):
        nm = maps[2 * i + 1]
        nq = maps[2 * i + 2]
        gm, gb = norm_hdr(nm)
        am, ab = norm_hdr(nq)
        c_m = math.sqrt(nm["alpha"] / 8.0) / 64.0
        gu_scale = target["mask"] * (c_m * target["gain"] / nm["scale"]) / unit
        dn_scale = d_scale * (128.0 * unit)
        qv_scale = qscale(nq) / (128.0 * unit)
        hdr = fo_headers[str(i)] if str(i) in fo_headers else [gm, gb, am, ab]
        with (ee / f"m{i}.bin").open("wb") as f:
            np.array(hdr, "<i8").tofile(f)
            for vec, sc in [(pt, gu_scale), (d_inv, dn_scale), (pt, qv_scale)]:
                np.rint(vec * sc).astype("<i8").tofile(f)

    # m31.bin & qfront.bin
    n31 = maps[63]
    g31_m, g31_b = norm_hdr(n31)
    u31 = math.sqrt(n31["alpha"] / 8.0) / 64.0 * target["gain"] / n31["scale"] * target["mask"] / unit
    with (ee / "m31.bin").open("wb") as f:
        np.array([g31_m, g31_b, 0, 0], "<i8").tofile(f)
        for vec, sc in [(pt, u31), (d_inv, d_scale * (128.0 * unit)), (pt, qscale(maps[64]))]:
            np.rint(vec * sc).astype("<i8").tofile(f)
    np.rint(pt * qscale(maps[0])).astype("<i8").tofile(ee / "qfront.bin")

    subprocess.run([str(convert_maps_bin), str(ee)], check=True)
    # Clean up intermediate .bin files
    for p in list(ee.glob("m*.bin")) + [ee / "qfront.bin"]:
        p.unlink(missing_ok=True)

    # 5b. Build h31masks.c128 (31 x 29 x 32768 complex128)
    # Matches prototypes/ee/pre.py + prototypes/eh/mask.py
    rope_last = rope_512[-1]
    sc = preset["scales"]
    gain_em = em_p31["native"]["gain"]
    shift = sc[28] / sc[22]
    sign_slot = np.where((z - 1) % S < S // 2, 1.0, -1.0)
    R_last = rope_last[(z // 8) % 64]
    corr = eh_mask_meta["gain"]
    # Build the 7 RoPE/slot-mask entries (indices 0..6) matching ec/schedule.py::masks(rope, 0, 256)
    loss_scale = 256.0
    m0 = sign_slot * (8.0 / (gain_em * shift)) * R_last
    m1 = (np.conj(R_last) / R_last / 2.0) * corr["qmask"]
    m2 = (1.0 / (4.0 * 256.0 * R_last)) * (sc[7] / sc[16]) * corr["value"]
    # Static masks indices 3..6 are zero/unit scaling factors in ec/schedule.py; verify if used by nisrvv3
    # Wait: let's match ec/schedule.py's exact 7 masks + 22 eh/mask.py masks!
    h_idx = z % 8
    band = (z // 8) % 8
    tick = z // 64
    eh_w = np.array(eh_rule["grid"]) / eh_rule["pivot_denominator"]
    eh_f = eh_rule["shape"]
    ea_w = np.array(ea_rule["grid"]) / ea_rule["pivot_denominator"]
    ea_f = ea_rule["shape"]

    v_unit = np.zeros(2048)
    v_unit[1] = 1.0
    unit_tile = np.tile(evaluate(v_unit), 32)

    h31_path = ee / "h31masks.c128"
    with h31_path.open("wb") as stream:
        for i in range(31):
            # Base 29 masks for layer i
            # Indices 0..6: RoPE & slot extraction masks (only 0,1,2 are dynamic; 3..6 are constants)
            rp = [
                m0,
                m1,
                m2,
                (band < 4).astype(np.complex128),
                ((band >= 4) & (band < 6)).astype(np.complex128),
                ((band >= 6) & (band < 7)).astype(np.complex128),
                (band == 7).astype(np.complex128),
            ]
            # Indices 7..28 (from ee/pre.py then updated by eh/mask.py)
            q_masks = [None] * 22
            q_masks[0] = (tick == (511 + 0) % 512).astype(np.complex128) * corr["kmask"]
            q_masks[1] = (tick == (511 + 4) % 512).astype(np.complex128) * corr["kmask"]
            q_masks[2] = (tick == (511 + 0) % 512).astype(np.complex128)
            q_masks[3] = (tick == (511 + 4) % 512).astype(np.complex128)

            grid = eh_w[i + 1]
            weight = np.repeat(((1.0 - grid.sum(-1)) / 512.0)[:, None], 512, axis=1)
            weight[:, [0, -2, -1]] += grid
            kl = (weight * np.log(512.0 * weight)).sum(-1)
            for p in range(4):
                q_masks[4 + p] = ((band == p) / (2.0 * math.sqrt(128.0) * eh_f["span"])).astype(np.complex128)
                q_masks[18 + p] = q_masks[4 + p] * weight[4 * h_idx + p, tick]
            q_masks[8] = ((kl[4 * h_idx + band % 4] - eh_f["mid"]) / eh_f["span"]).astype(np.complex128)
            q_masks[9] = np.zeros(S, dtype=np.complex128)
            q_masks[10] = np.full(S, 65536.0, dtype=np.complex128)
            pos_idx = 11
            for p in range(1, 4):
                q_masks[pos_idx] = ((band < 8 - p) * 65536.0).astype(np.complex128)
                q_masks[pos_idx + 1] = ((band >= 8 - p) * 65536.0).astype(np.complex128)
                pos_idx += 2
            q_masks[17] = unit_tile.astype(np.complex128)
            layer_masks = np.asarray([*rp, *q_masks], dtype="<c16")
            assert layer_masks.shape == (29, S)
            layer_masks.tofile(stream)

    # 5c. Build embank.i64 + embank.txt (32 layers: layers 1..31 + layer 0 appended) -> run ntt_embank
    q_primes = preset["q"][:23]
    q_roots = [primitive_2n_root(p) for p in q_primes]
    R_512 = rope_512[:, (z[:512] // 8) % 64]

    def rounded_i64(a: np.ndarray, scale: float) -> np.ndarray:
        val = np.rint(invert(a) * scale)
        assert np.isfinite(val).all() and np.max(np.abs(val)) < (1 << 62)
        return val.astype("<i8")

    def prepare_ramp(arm: int, layer_idx: int):
        top = em_p31["widths"]["center" if arm == 4 else "product"]
        s = sc[top]
        step = np.array(em_rule["step_bias"][layer_idx])
        m = np.array(em_rule["grid"][layer_idx]) / 20.0
        span_v = em_rule["shape"]["span"]
        mid_v = em_rule["shape"]["mid"]
        n_col = np.arange(1, 513)[:, None]
        if arm == 4:
            j_idx = (band % 4) + 4 * h_idx
            off = step[j_idx] / span_v
            ax = off * tick / 512.0
            adj = np.stack([offset_kl(m, k) for k in range(1, 513)])
            sh = (adj[:, j_idx[:64]] - mid_v) / span_v + off[:64] * (1.0 - n_col / 512.0)
            return top, s, ax, 0.0 * ax, sh
        j_idx = h_idx * 4 + arm
        w = (band == arm) / (2.0 * math.sqrt(128.0) * span_v)
        ax = w * m[j_idx, 0] * (tick == 0)
        bx = w * (m[j_idx, 1] * (tick == 511) + m[j_idx, 2] * (tick == 0))
        c_mat = (w[:64] * (1.0 - m[j_idx[:64]].sum(-1)))[None, :] / n_col
        return top, s, ax, bx, c_mat

    layout = []
    embank_i64 = ee / "embank.i64"
    with embank_i64.open("wb") as f:
        def emit_entry(name: str, mat: np.ndarray, k_primes: int) -> None:
            m2 = mat.reshape(-1, mat.shape[-1])
            assert m2.dtype == np.dtype("<i8")
            layout.append((name, m2.shape[0], m2.shape[1], k_primes))
            m2.tofile(f)

        gain0 = 8.0 / (gain_em * shift)
        phase0 = gain0 * R_512
        a_split = float(2 ** 33)
        emit_entry("sign", rounded_i64(sign_slot, a_split), 23)
        emit_entry("first", rounded_i64(phase0, sc[22] / a_split), 23)
        for j_r, r_arr in enumerate(
            (np.conj(R_512) / R_512 / 2.0 * corr["qmask"], 1.0 / (4.0 * 256.0 * R_512) * sc[7] / sc[16] * corr["value"]),
            1,
        ):
            emit_entry(f"rope{j_r}", rounded_i64(r_arr, sc[18]), 19)
        for j_p, top_p, g_p in [(7, 16, corr["kmask"]), (9, 7, 1.0)]:
            emit_entry(f"push{j_p}", rounded_i64(g_p * (z < 64), sc[top_p]), top_p + 1)
        # Layers 1..31 followed by layer 0 (total 32 layers, matching adapters/t1full/pre.py::bank())
        layer_order = list(range(1, 32)) + [0]
        for p_arm in range(5):
            A_list = []
            C_list = []
            top_arm = 0
            for lidx in layer_order:
                top_arm, s_arm, ax, bx, c_arm = prepare_ramp(p_arm, lidx)
                if p_arm == 4:
                    A_list.append(rounded_i64(ax, s_arm))
                else:
                    A_list.extend([rounded_i64(ax, s_arm), rounded_i64(bx, s_arm)])
                C_list.append(rounded_i64(c_arm, s_arm))
            emit_entry(f"a{p_arm}", np.stack(A_list), top_arm + 1)
            emit_entry(f"c{p_arm}", np.stack(C_list), top_arm + 1)

    with (ee / "embank.txt").open("w") as mf:
        print(len(layout), file=mf)
        for qp, qr in zip(q_primes, q_roots):
            print(qp, qr, file=mf)
        for name, rows, n_len, k_p in layout:
            print(name, rows, n_len, k_p, file=mf)

    subprocess.run([str(ntt_embank_bin), str(ee)], check=True)
    embank_i64.unlink(missing_ok=True)
    print(f"[export:masks] Done in {time.monotonic() - t0:.1f}s", flush=True)


# ---- Stage 6: NI_TABLES_DIR (gg/{full.f64,static.c128} + gv/{query.f64,bos.c128}) ----

def export_gg_gv_tables(calib: Path, out_dir: Path, rope_512: np.ndarray) -> None:
    """Generate `NI_TABLES_DIR` tables read by `nisrvv3` and `libt1hs_opt.so`."""
    t0 = time.monotonic()
    print("[export:tables] Generating gg/{full.f64,static.c128} and gv/{query.f64,bos.c128}...", flush=True)
    tables = out_dir / "tables"
    gg = tables / "gg"
    gv = tables / "gv"
    gg.mkdir(parents=True, exist_ok=True)
    gv.mkdir(parents=True, exist_ok=True)

    fr = read_json(calib / "fr_fv80n.json")
    f_shape = fr["shape"]

    # 6a. gg/static.c128
    rates = np.stack([G_SLOT < 4, G_SLOT < 2, (G_SLOT >= 2) & (G_SLOT < 4)]) / (
        2.0 * math.sqrt(128.0) * f_shape["span"] * (0.125 ** 2)
    )
    np.array([*rates, UNIT_DX], dtype="<c16").tofile(gg / "static.c128")

    # 6b. gg/full.f64 (50 + 31*4*3 = 422 vectors of N=65536 float64 = 211 MiB)
    basis = invert(np.array([(T_SLOT == 0) * (G_SLOT == b) * v for v in (1.0, 1j) for b in range(8)]))
    val = invert((T_SLOT == 0).astype(np.float64))
    query_gg = np.array([invert(rope_512[:, D_SLOT_DX[:512]].conj() * (G_SLOT[:512] % 4 == a)) for a in range(4)])
    x_pos = np.arange(1, 513)[:, None]
    sizes = []
    with (gg / "full.f64").open("wb") as out:
        def emit(arr: np.ndarray) -> None:
            v = np.ascontiguousarray(arr, dtype="<f8")
            assert np.isfinite(v).all()
            sizes.append(v.size)
            v.tofile(out)

        emit(basis)
        emit(val)
        emit(rope_512.view("<f8"))
        emit(query_gg)
        for i in range(31):
            m = np.array(fr["grid"][i + 1]) / fr["pivot_denominator"]
            bias = np.array(fr["step_bias"][i + 1])
            adj = np.stack([offset_kl(m, n) for n in range(1, 513)])
            a = 4 * H_SLOT + G_SLOT % 4
            for b in range(4):
                if b < 3:
                    left = rates[b] * m[a, 0] * (T_SLOT == 0)
                    right = rates[b] * (m[a, 1] * (T_SLOT == 511) + m[a, 2] * (T_SLOT == 0))
                    repeated = rates[b, :64] * (1.0 - m[a[:64]].sum(-1)) / x_pos
                else:
                    left = bias[a] * T_SLOT / (512.0 * f_shape["span"])
                    right = -left
                    a0 = a[:64]
                    repeated = (adj[:, a0] - f_shape["mid"] + bias[a0] * (1.0 - x_pos / 512.0)) / f_shape["span"]
                for mat in map(invert, (left, right, repeated)):
                    emit(mat)
    assert sum(sizes) == (50 + 31 * 4 * 3) * N

    # 6c. gv/query.f64 (512 x 2048 float64 = 8 MiB)
    query_gv = invert(rope_512[:, D_SLOT_GV[:1024]].conj())
    assert query_gv.shape == (512, 2048)
    query_gv.astype("<f8").tofile(gv / "query.f64")

    # 6d. gv/bos.c128 (31 x 2 x 64 x 8 complex128 = 496 KiB)
    bos_c64 = np.memmap(out_dir / "stage_base/tmp/ee/bos.c64", mode="r", dtype="<c8", shape=(32, 2, 2, 4, 512, 8, 8))
    bos_gv = place_bos(bos_c64)[:31].astype("<c16")
    assert bos_gv.shape == (31, 2, 64, 8)
    bos_gv.tofile(gv / "bos.c128")

    print(f"[export:tables] Done in {time.monotonic() - t0:.1f}s", flush=True)


# ---- Stage 7: Model-independent CtS0 first.i128 + plan.json via hostplan ----

def export_hostplan(hostplan_bin: Path, out_dir: Path) -> None:
    edges_dir = out_dir / "edges"
    edges_dir.mkdir(parents=True, exist_ok=True)
    if not hostplan_bin.is_file():
        print(
            f"[export:hostplan] SKIP: {hostplan_bin} not found. Build it via `bash scripts/build.sh hostplan` (from src/decoder/tools/hostplan.rs)\n"
            f"  and run `{hostplan_bin} {edges_dir}` to generate edges/first.i128 + edges/plan.json.",
            flush=True,
        )
        return
    print(f"[export:hostplan] Generating {edges_dir}/first.i128 + plan.json...", flush=True)
    subprocess.run([str(hostplan_bin), str(edges_dir)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Deterministically export HF Meta-Llama-3.1-8B-Instruct weights to FHE runtime tables."
    )
    ap.add_argument("--model-dir", type=Path, required=True, help="Local HF Meta-Llama-3.1-8B-Instruct directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output root for plans/, tables/, edges/, stage_base/")
    ap.add_argument("--bin-dir", type=Path, default=Path("./work/bin"), help="Directory with convert_maps, ntt_embank, hostplan")
    ap.add_argument(
        "--plans-src",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets/plans",
        help="Path to bundled weight-free assets/plans directory",
    )
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Thread workers for edge packing")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    ap.add_argument(
        "--stage",
        choices=["all", "plans", "bos", "edges", "interior", "masks", "tables", "hostplan"],
        default="all",
        help="Run all stages or a single stage",
    )
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(args.threads)

    model_dir = args.model_dir.resolve()
    out_dir = args.out_dir.resolve()
    plans_src = args.plans_src.resolve()
    calib = plans_src / "calib"
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = HFWeights(model_dir)
    t_all = time.monotonic()

    if args.stage in ("all", "plans"):
        export_plans(plans_src, out_dir)

    rope_512 = None
    if args.stage in ("all", "bos"):
        rope_512 = export_bos(model_dir, weights, out_dir)
    if args.stage in ("all", "edges"):
        export_edges(weights, calib, out_dir, args.workers)
    if args.stage in ("all", "interior"):
        export_interior(weights, calib, out_dir)
    if args.stage in ("all", "masks"):
        if rope_512 is None:
            rope_512 = compute_rope_512(model_dir)
        export_masks_and_maps(
            calib,
            out_dir,
            rope_512,
            args.bin_dir / "convert_maps",
            args.bin_dir / "ntt_embank",
        )
    if args.stage in ("all", "tables"):
        if rope_512 is None:
            rope_512 = compute_rope_512(model_dir)
        export_gg_gv_tables(calib, out_dir, rope_512)
    if args.stage in ("all", "hostplan"):
        export_hostplan(args.bin_dir / "hostplan", out_dir)

    print(f"\n[export] Complete in {time.monotonic() - t_all:.1f}s. Exported layout under {out_dir}:")
    print(f"  export NI_PLANS_DIR={out_dir / 'plans'}")
    print(f"  export NI_TABLES_DIR={out_dir / 'tables'}")
    print(f"  export NI_EDGES_DIR={out_dir / 'edges'}")
    print(f"  export NI_STAGE_BASE={out_dir / 'stage_base'}")


if __name__ == "__main__":
    main()
