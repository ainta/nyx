"""Self-contained CKKS slot/ring linear-algebra primitives for Llama-3.1-8B-Instruct table export.

All routines are deterministic CPU FP64/PyTorch implementations of the canonical
embedding (`evaluate`/`invert`), small-ring orbit folding (`Orbits`, `cf_gu`,
`down_proj_table`, `qkv_coeff_table`), attention GV/O packing (`gv_qkv_weights`,
`gv_o_table`, `dx_o_table`, `prepare_kv`), and RoPE/slot mask transforms.

Zero Meta weights or host paths are embedded here.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

N = 65536
S = 32768
D = 4096
H = 2048


# ---- Canonical CKKS slot <-> coefficient transforms (power-of-5 ordering) ----

@lru_cache(None)
def constants(L: int) -> tuple[np.ndarray, np.ndarray]:
    k = np.fromiter((pow(5, j, 4 * L) // 4 for j in range(L)), np.int64, count=L)
    return k, np.exp(0.5j * np.pi * np.arange(L) / L)


def evaluate(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1] // 2
    idx, w = constants(n)
    v = x[..., :n] + 1j * x[..., n:]
    return (np.fft.ifft(v * w, axis=-1) * n)[..., idx]


def invert(y: np.ndarray) -> np.ndarray:
    n = y.shape[-1]
    idx, w = constants(n)
    z = np.empty_like(y, dtype=np.complex128)
    z[..., idx] = y
    c = np.fft.fft(z, axis=-1) / n * np.conj(w)
    return np.concatenate((c.real, c.imag), axis=-1)


def rot(z: np.ndarray, step: int) -> np.ndarray:
    return np.roll(z, -step, axis=-1)


def shift_coeff(a: np.ndarray, j: int) -> np.ndarray:
    """Coefficients of mask `a` (len N=65536) rotated right by j 64-slot groups."""
    src = (np.arange(N) * pow(5, 64 * j, 2 * N)) % (2 * N)
    return np.where(src < N, 1.0, -1.0) * a[src % N]


def bitrev(n: int) -> np.ndarray:
    assert n >= 1 and (n & (n - 1)) == 0
    i = np.arange(n)
    x = i * 0
    for b in range(n.bit_length() - 1):
        x = 2 * x + ((i >> b) & 1)
    return x


def roots(m: int) -> np.ndarray:
    return np.exp(2j * np.pi * (4 * constants(m)[0] + 1) / (4 * m))


def span(z: np.ndarray, g: int, w: int) -> np.ndarray:
    y = z ** (2 * g)
    return (z ** g) * (1 + sum(y ** i for i in range(w)))


def synthesis(d: int, g: int, w: int = 16) -> np.ndarray:
    h = d // 2
    z = roots(d * g).reshape(2 * g, h).T
    M = z[None] ** (-np.arange(g)[:, None, None]) / (2 * g)
    b = span(z[:, 0], g, w)
    alt = (-1.0) ** np.arange(2 * g)
    M[0] = (1 + 1j * (b[:, None].real - alt) / b[:, None].imag) / (4 * g)
    return M


def analysis(d: int, b: int) -> np.ndarray:
    h = d // 2
    z = roots(b * h).reshape(b, h)
    A = z[None] ** np.arange(b)[:, None, None]
    return np.concatenate([A * (1 - 1j) * 0.5, A * (1 + 1j) * 0.5], axis=1)


# ---- Small-ring orbit rounder (GU, QKV, D linear projections) ----

class Orbits:
    def __init__(self, d: int, b: int, g: int, device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        self.d = d
        self.b = b
        self.g = g
        self.h = h = d // 2
        self.begin = int(g == 8)
        self.M = self._t(synthesis(d, g, 0))[self.begin:].contiguous()
        self.A = self._t(analysis(d, b))
        j = torch.arange(h, dtype=torch.long, device=self.device)
        pos, w = constants(h)
        idx = self._t(pos)
        q = self._t(np.argsort(pos))
        self.gather = (q[:, None] * h + (q[:, None] + j[None, :]) % h).T.contiguous().flatten()
        self.scatter = (((j[None, :] - j[:, None]) % h) * h + idx[:, None]).flatten()
        self.tw = self._t(w)
        Y = roots(2 * h * g).reshape(2 * g, h)
        R = Y[None] ** np.arange(g)[:, None, None]
        R[0] = 1 + Y ** g
        self.R = self._t(R[self.begin:])

    def _t(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), device=self.device)

    def round(self, c: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
        z = c.flatten(-2).index_select(-1, self.gather).view(c.shape)
        u = torch.fft.fft(z, dim=-1, norm="forward") * self.tw.conj()
        s = float(1 << bits)
        r = torch.view_as_complex(torch.round(torch.view_as_real(u) * s))
        e = torch.fft.ifft((r / s - u) * self.tw, dim=-1, norm="forward")
        return e.flatten(-2).index_select(-1, self.scatter).view(c.shape), r


def cf_gu_table(op: Orbits, W: torch.Tensor, bits: int = 16) -> np.ndarray:
    """Encode stacked [gate; up] weight matrix (28672 x 4096) into CF GU int32 table."""
    d, h = op.d, op.h
    a = op.A[0]
    p = torch.as_tensor(bitrev(8)[:7], device=W.device)
    q = torch.as_tensor(bitrev(h), device=W.device)
    idx = torch.as_tensor(constants(h)[0], device=W.device)
    w = W.view(2, 7, h, d).index_select(1, p).index_select(2, q)
    vals = []
    acc = torch.zeros((d, d), device=W.device, dtype=torch.float64)
    for j in range(7):
        acc.add_(w[:, j].reshape(d, d))
        z = torch.complex(*acc.chunk(2, 0))
        z = torch.fft.ifft(z * op.tw[:, None], dim=0, norm="forward").index_select(0, idx)
        z = z.view(h, 2, h)
        r = torch.stack([(z * a[None]).sum(1), (z * a.conj()[None]).sum(1)])
        _, integer = op.round(r, bits)
        vals.append(
            torch.cat((integer.real, integer.imag), dim=-1)
            .transpose(0, 1)
            .to(torch.int32)
            .contiguous()
        )
    return torch.stack(vals).numpy()


def down_proj_table(W_down: np.ndarray, bits: int = 26) -> np.ndarray:
    """Encode MLP down_proj (4096 x 14336) into 2-chart int32 table."""
    W = np.pad(W_down * (4.0 * 2.0 / 128.0), ((0, 0), (0, 2048)))
    h = torch.from_numpy(W).view(4096, 4, 4096)
    a = torch.from_numpy(analysis(8192, 2))
    u, tw = constants(4096)
    q = np.argsort(u)
    idx = torch.from_numpy((q[None, :] * 4096 + (q[None, :] + np.arange(4096)[:, None]) % 4096).reshape(-1))
    t = torch.from_numpy(tw)
    mats = []
    for k in range(2):
        z = torch.complex(
            torch.einsum("ilt,lt->it", h, a[k].real),
            torch.einsum("ilt,lt->it", h, a[k].imag),
        )
        w = z.flatten().index_select(0, idx).view(4096, 4096)
        c = torch.fft.fft(w, norm="forward") * t.conj()
        vi = torch.view_as_complex(torch.round(torch.view_as_real(c) * (2 ** bits)))
        mats.append(torch.cat((vi.real, vi.imag), dim=1).int().contiguous().numpy())
    return np.stack(mats)


def qkv_coeff_table(op: Orbits, W: np.ndarray, bits: int = 16) -> np.ndarray:
    """Encode 8192 x 4096 folded QKV operator into int32 coefficient table."""
    Wt = torch.from_numpy(np.ascontiguousarray(W, dtype=np.float64))
    h = op.h
    a = op.A[0]
    p = torch.as_tensor(bitrev(h))
    i = torch.as_tensor(constants(h)[0])
    arr = []
    for j in (0, 1):
        m = torch.complex(Wt[j * h : (j + 1) * h], Wt[(j + 2) * h : (j + 3) * h]).index_select(0, p)
        z = torch.fft.ifft(m * op.tw[:, None], dim=0, norm="forward").index_select(0, i).view(h, 2, h)
        c = torch.stack(((z * a[None]).sum(1), (z * a.conj()[None]).sum(1)))
        _, u = op.round(c, bits)
        arr.append(
            torch.cat((u.real, u.imag), dim=-1).transpose(0, 1).int().contiguous().numpy()
        )
    return np.stack(arr)


# ---- Phase / GV QKV carrier encoding & O projection tables ----

_SLOT_IDX = np.arange(S)
T_SLOT, G_SLOT, H_SLOT = np.indices((512, 8, 8)).reshape(3, -1)
D_SLOT_DX = (8 * T_SLOT + G_SLOT) % 64
D_SLOT_GV = (4 * T_SLOT + G_SLOT // 2) % 64
P_SLOT_GV = G_SLOT % 2

# Monomials for EC (front layer 0) and GV (layers 1..31)
_BASE_EC = np.zeros(2 * 8192)
_BASE_EC[1] = 1.0
_U_EC = evaluate(_BASE_EC)

_BASE_X = np.zeros(N)
_BASE_X[1] = 1.0
_X_GV = evaluate(_BASE_X)
_SIGN_GV = np.where((_SLOT_IDX - 1) % S < S // 2, 1, -1)
_C_GV = _X_GV * (_SIGN_GV - 1j * rot(_SIGN_GV, 8192))
_PHASE_GV = _C_GV[:4096]
_OTHER_GV = _C_GV[4096:8192] / _PHASE_GV

_UNIT0 = np.zeros(2048)
_UNIT0[1] = 1.0
UNIT_DX = np.tile(evaluate(_UNIT0), 32)


def ec_phase_weights(W_qkv: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """EC 6-field Fourier encoding used for layer 0 (`qfront.i32`)."""
    assert W_qkv.shape == (6144, 4096)
    j = np.arange(512)
    h = j % 8
    d = j // 8
    col = np.stack([128 * (4 * h + p) + d for p in range(4)] + [4096 + 128 * h + d, 5120 + 128 * h + d])
    sign = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0])[:, None]
    order = (1, 5, 9, 13, 2, 10)
    jj = (np.arange(8192) + 1) % 8192
    out = np.empty((8192, 4096), dtype=np.float64)
    for c0 in range(0, 4096, 128):
        X = W_qkv[:, c0 : c0 + 128].T
        Z = (X[..., col] + 1j * sign * X[..., col + 64]) * gain[:, None]
        enc = sum((Z[..., p, jj % 512] * (_U_EC[jj] ** k)).real for p, k in enumerate(order))
        out[:, c0 : c0 + 128] = enc.T
    return out


def gv_qkv_weights(W_qkv: np.ndarray, gk: float = 0.125, gv: float = 0.25) -> np.ndarray:
    """GV 4-channel period-1024 QKV encoding used for layers 1..31 (`q0..q30.i32`)."""
    assert W_qkv.shape == (6144, 4096)
    i = 128 * (4 * H_SLOT[:1024] + P_SLOT_GV[:1024]) + D_SLOT_GV[:1024]
    j = 4096 + 128 * H_SLOT[:1024] + D_SLOT_GV[:1024]
    gains = np.array([gk, gk, gk, gv])[:, None]
    out = np.empty((8192, 4096), dtype=np.float64)
    for c0 in range(0, 4096, 64):
        X = W_qkv[:, c0 : c0 + 64].T
        F = np.stack(
            [X[..., k] - 1j * X[..., k + 64] for k in (i, i + 256)]
            + [X[..., k] + 1j * X[..., k + 64] for k in (j, j + 1024)],
            axis=-2,
        )
        Fg = F * gains
        z = sum(np.tile(Fg[..., m, :], 4) * (_X_GV[:4096] ** (8 * m)) for m in range(4)) / 4.0 / _PHASE_GV
        y = z.imag / _OTHER_GV.imag
        x = z.real - _OTHER_GV.real * y
        out[:, c0 : c0 + 64] = rot(np.concatenate((x, y), axis=-1), 1).T
    return out


def gv_o_table(W_o: np.ndarray, scale: float) -> tuple[np.ndarray, int]:
    """GV direct-dense int16 O-projection table (`o1..o31.i16`)."""
    i = np.arange(4096)
    t = (np.arange(1024)[:, None] + 1 + i) % 1024
    idx = np.stack(
        [128 * (H_SLOT[:1024] * 4 + (G_SLOT[:1024] + 2 * m) % 4) + D_SLOT_GV[:1024] for m in range(2)]
    )
    U = idx[:, t]
    Z = W_o[i, U] - 1j * W_o[i, U + 64]
    B = invert(Z) * scale
    amp = max(1, math.ceil(float(np.max(np.abs(B))) / 32600.0))
    q = np.rint(B / amp)
    assert np.max(np.abs(q)) < 32768
    return q.astype("<i2"), amp


def dx_o_table(W_o: np.ndarray, scale: float) -> tuple[np.ndarray, int]:
    """DX monomial-packed int16 O-projection table (`o0.i16` for layer 0)."""
    def ordinal(j: np.ndarray, q: int) -> np.ndarray:
        h = j % 8
        g = (j // 8) % 8
        d = (j // 8) % 64
        return 128 * (4 * h + (g + q) % 4) + d

    r = np.arange(4096)
    i = (np.arange(1024)[:, None] + 1 + r) % 1024
    Z = np.empty((2, 1024, 4096), np.complex128)
    for m in range(2):
        a = ordinal(i, m * 2)
        b = ordinal(i, m * 2 + 1)
        A = W_o[r, a] - 1j * W_o[r, a + 64]
        B = W_o[r, b] - 1j * W_o[r, b + 64]
        Z[m] = (A + B * UNIT_DX[i].conj()) * 0.5
    w = invert(Z) * scale
    amp = max(1, math.ceil(float(np.max(np.abs(w))) / 32600.0))
    q = np.rint(w / amp)
    assert np.max(np.abs(q)) < 32767
    return q.astype("<i2"), amp


def prepare_kv_dx(K: np.ndarray, V: np.ndarray, b: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Pack (512, 8, 128) K and V tensors into DX complex slot pages (used for bos.c64)."""
    assert K.shape == V.shape == (512, 8, 128)
    def pages(X: np.ndarray) -> np.ndarray:
        return np.array([
            X[(T_SLOT - c * b) % 512, H_SLOT, (D_SLOT_DX + 8 * a) % 64]
            + 1j * X[(T_SLOT - c * b) % 512, H_SLOT, 64 + (D_SLOT_DX + 8 * a) % 64]
            for c in range(8 // b)
            for a in range(b)
        ])
    return pages(K), pages(V)


def place_bos(warm_c64: np.ndarray) -> np.ndarray:
    """Repack (32, 2, 2, 4, 512, 8, 8) bos.c64 into (32, 2, 64, 8) GV/GG BOS layout."""
    return np.concatenate([warm_c64[:, :, c, :, 4 * c] for c in (0, 1)], axis=2).reshape(32, 2, 64, 8)


def offset_kl(m: np.ndarray, n: int) -> np.ndarray:
    """Length-dependent attention centering offset."""
    u = 1.0 - m.sum(-1)
    if n == 1:
        return np.zeros_like(u)
    a = m if n >= 3 else np.stack((m[:, 0] + m[:, 1], m[:, 2]), axis=-1)
    w = u[:, None] + n * a
    return ((w * np.log(w)).sum(-1) + (n - a.shape[-1]) * u * np.log(u)) / n + math.log(512.0 / n)


def primitive_2n_root(p: int) -> int:
    """Smallest primitive 2N-th root of unity mod p (N = 65536)."""
    for g in range(2, 256):
        c = pow(g, (p - 1) // (2 * N), p)
        if pow(c, N, p) == p - 1:
            break
    else:
        raise ValueError(f"No primitive 2N-th root found for prime {p}")
    w = (c * c) % p
    r = c
    for _ in range(N - 1):
        c = (c * w) % p
        if c < r:
            r = c
    return r
