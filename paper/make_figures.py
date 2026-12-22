#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for fheserve_paper (acmart style)."""
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "Libertinus Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_latency_path():
    """Single-column vector dot-and-bar progression on 1x NVIDIA B200."""
    # (label, ms, kind) where kind in:
    #   'inter8'  = interactive 8-stage
    #   'inter7'  = interactive 7-stage (open marker)
    #   'ni7'     = non-interactive 7-stage (open blue)
    #   'ni8'     = non-interactive 8-stage (filled blue)
    stages = [
        ("B200 baseline (ctx 512, 214 lifts)",          4918.8, "inter8"),
        ("+ cached weights & CUDA graphs",              3366.0, "inter8"),
        ("+ narrow entry & seeded upload",              2869.5, "inter8"),
        ("+ subring projections & 66 lifts",            1362.8, "inter8"),
        ("+ resident lifts & direct attention",         1191.3, "inter8"),
        ("+ floor-64 attention & single-prime",          972.4, "inter8"),
        ("+ batched embed/head & parallel CRT",          804.6, "inter8"),
        ("+ 8-stage near-lossless decoder",              705.3, "inter8"),
        ("+ 7-stage attention (3× KL)",                  666.1, "inter7"),
        ("Non-int. v1 (7-stage + hybrid argmax)",       1128.1, "ni7"),
        ("Non-int. v2 (8-stage, resident, tv13)",        975.2, "ni8"),
        ("Non-int. v3 (+ multi-LUT, 28.6K graph)",       945.65, "ni8"),
    ]

    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    y = np.arange(len(stages))[::-1]

    # Subtle separator between interactive and non-interactive groups
    sep_y = 2.5
    ax.axhline(sep_y, color="#94A3B8", linestyle="--", linewidth=0.65, zorder=1)
    ax.text(5.32, sep_y + 0.16, "Interactive (1 round/tok)", fontsize=6.4, color="#64748B",
            ha="right", va="bottom", style="italic")
    ax.text(5.32, sep_y - 0.18, "Non-interactive (0 rounds)", fontsize=6.4, color="#1D4ED8",
            ha="right", va="top", style="italic")

    # Vertical 1.0 s (1 tok/s) reference line
    ax.axvline(1.0, color="#CBD5E1", linestyle=":", linewidth=0.8, zorder=1)
    ax.text(1.04, 11.45, "1 tok/s", fontsize=6.2, color="#64748B", ha="left", va="top")

    for idx, (label, ms, kind) in enumerate(stages):
        yi = y[idx]
        sec = ms / 1000.0
        is_ni = kind.startswith("ni")
        is_open = kind.endswith("7")
        col = "#1D4ED8" if is_ni else "#475569"
        ax.hlines(yi, 0, sec, color="#CBD5E1" if not is_ni else "#BFDBFE", linewidth=1.2, zorder=2)
        ax.scatter(
            [sec], [yi],
            s=28 if is_ni else 22,
            facecolors="white" if is_open else col,
            edgecolors=col,
            linewidths=1.1,
            zorder=4,
        )
        txt = f"{sec:.3f} s" if sec < 1.0 else f"{sec:.2f} s"
        ax.text(sec + 0.11, yi, txt, va="center", ha="left", fontsize=6.6,
                color="#1E3A8A" if kind == "ni8" else "#334155",
                fontweight="bold" if idx == len(stages) - 1 else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in stages], fontsize=6.6)
    ax.set_xlabel("Seconds per generated token (1× B200)")
    ax.set_xlim(0, 5.65)
    ax.set_ylim(-0.6, len(stages) - 0.2)
    ax.grid(axis="x", color="#F1F5F9", linewidth=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout(pad=0.35)
    out_path = OUT / "fig_latency_path.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def cheb_eval(coeffs, x):
    t0 = np.ones_like(x)
    t1 = x
    res = coeffs[0] + coeffs[1] * x
    for ci in coeffs[2:]:
        t2 = 2.0 * x * t1 - t0
        res = res + ci * t2
        t0, t1 = t1, t2
    return res


def fit_cheb_softplus(a, b, scale=0.80, beta=14.0, deg=19, M=2000):
    k = np.arange(M)
    theta = np.pi * (k + 0.5) / M
    u = np.cos(theta)
    t = 0.5 * (a + b) + 0.5 * (b - a) * u
    bt = beta * t
    ft = scale * np.where(bt > 50, bt, np.log1p(np.exp(np.minimum(bt, 50)))) / beta
    coeffs = []
    for j in range(deg + 1):
        w = 2.0 / M if j > 0 else 1.0 / M
        coeffs.append(float(w * np.sum(ft * np.cos(j * theta))))
    return coeffs


def eval_p2(a, b, coeffs, z):
    hw = (b - a) / 2.0 * 22.0
    ct = (2.0 * 3.0 / 22.0 + (a + b)) / (b - a)
    tau = z / hw - ct
    v = cheb_eval(coeffs, tau)
    return v * v


def make_glitch_tail():
    """Single-column vector plot of Chebyshev softplus^2 tail overflow vs widened fix."""
    # Exact verified coefficients from assets/softplus.txt
    def_a, def_b = -0.85, 1.05
    def_c = [
        0.3554616109764212, 0.5382495128066159, 0.19557273727393218,
        -0.02002114413883282, -0.03461045671936859, 0.01084980082512614,
        0.012042031147345292, -0.006674901202442936, -0.004928379551027801,
        0.004276864852833494, 0.0020391240006634916, -0.002764777684745416,
        -0.0007485967937273814, 0.0017762161226884737, 0.00016526103441329675,
        -0.0011239471578627443, 8.235712816752555e-05, 0.0006956177551375557,
        -0.00016812803546591062, -0.0004179699660566351,
    ]
    wide_a, wide_b = -1.50, 1.30
    wide_c = fit_cheb_softplus(wide_a, wide_b, scale=0.80, beta=14.0, deg=19)

    z = np.linspace(-35.0, 32.0, 800)
    y_def = eval_p2(def_a, def_b, def_c, z)
    y_wide = eval_p2(wide_a, wide_b, wide_c, z)

    fig, ax = plt.subplots(figsize=(3.35, 2.05))
    ax.axvspan(-15.7, 26.1, color="#F8FAFC", zorder=0)
    ax.axvspan(-30.0, -15.7, color="#ECFDF5", zorder=0)

    ax.plot(z, y_def, color="#B91C1C", linestyle="--", linewidth=1.25,
            label=r"Default $[-15.7,+26.1]$ (cliff $-17.1\sigma$)")
    ax.plot(z, y_wide, color="#0F766E", linestyle="-", linewidth=1.35,
            label=r"Widened $[-30.0,+31.6]$ (cliff $-31.7\sigma$)")

    z_gl = -18.13
    p_def_gl = float(eval_p2(def_a, def_b, def_c, np.array([z_gl]))[0])
    p_wide_gl = float(eval_p2(wide_a, wide_b, wide_c, np.array([z_gl]))[0])
    p_top = float(eval_p2(def_a, def_b, def_c, np.array([15.0]))[0])

    ax.axvline(z_gl, color="#B91C1C", linestyle=":", linewidth=0.8, alpha=0.85)
    ax.axhline(p_top, color="#94A3B8", linestyle=":", linewidth=0.7)
    ax.scatter([z_gl], [p_def_gl], s=22, color="#B91C1C", zorder=5)
    ax.scatter([z_gl], [p_wide_gl], s=22, color="#0F766E", zorder=5)

    ax.annotate(f"{p_def_gl:.2f} (> top-1)", xy=(z_gl, p_def_gl), xytext=(-33.8, 1.8),
                fontsize=6.4, color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.7))
    ax.annotate(r"$7.4\times 10^{-8}$", xy=(z_gl, p_wide_gl), xytext=(-33.2, 2e-6),
                fontsize=6.4, color="#0F766E",
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.7))
    ax.text(-15.8, 3.0e-4, r"token 82000 ($z=-18.13$)", fontsize=6.0, color="#991B1B",
            ha="left", va="center", rotation=90)
    ax.text(17.5, p_top * 3.8, r"typical top-1 ($\approx 0.30$)", fontsize=6.0,
            color="#475569", ha="center", va="bottom")

    ax.set_yscale("log")
    ax.set_xlim(-35, 32)
    ax.set_ylim(1e-8, 3e1)
    ax.set_xlabel(r"Standardized logit $z = (x - \mu)/\sigma$")
    ax.set_ylabel(r"Chebyshev output $P(z)^2$")
    ax.grid(True, which="major", color="#E2E8F0", linewidth=0.45, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
              framealpha=0.95, borderpad=0.35, handlelength=1.8)

    fig.tight_layout(pad=0.35)
    out_path = OUT / "fig_glitch_tail.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    make_latency_path()
    make_glitch_tail()
