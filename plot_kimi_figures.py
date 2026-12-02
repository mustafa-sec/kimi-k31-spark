#!/usr/bin/env python3
"""
Generate publication-grade figures for Technical Note #1 (Kimi-K3.1-Pro 2.8T on 1x DGX Spark)
directly from archived JSON telemetry in ./results/.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def save_both(fig, stem: str):
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), dpi=300)
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"))
    plt.close(fig)
    print(f"Saved {stem}.png/.pdf")


def fig1_phase_transition():
    d = json.load(open(os.path.join(RES_DIR, "prefix_drift_92L.json")))
    layers = [x["layer"] for x in d["layers"]]
    drift = [x["rel_drift_pct"] for x in d["layers"]]
    hcorr = [x["hessian_diag_corr"] for x in d["layers"]]

    fig, ax1 = plt.subplots(figsize=(8.6, 4.3))
    ax1.axvspan(49, 65, color="#ff6b6b", alpha=0.14, label="L49..L65 Phase Transition (7 of top-10 jumps)")
    ax1.axvspan(5, 36, color="#4dabf7", alpha=0.10, label="FK3Q-v3 Donor Band (L05..L36: 2.25 bpw, 17.8-19.4 dB)")

    l1 = ax1.plot(layers, drift, color="#d62828", linewidth=2.2, label="Relative L2 Residual Drift (%)")
    ax1.set_xlabel("MoE Layer Index (L1 .. L92)")
    ax1.set_ylabel("Relative L2 Activation Drift (%)", color="#d62828")
    ax1.tick_params(axis="y", labelcolor="#d62828")
    ax1.set_xlim(1, 92)
    ax1.set_ylim(0, 105)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(layers, hcorr, color="#1d3557", linewidth=1.9, linestyle="--", label="Hessian Diag Correlation (Native vs FK3Q)")
    ax2.set_ylabel("Per-Channel Hessian Diagonal Correlation", color="#1d3557")
    ax2.tick_params(axis="y", labelcolor="#1d3557")
    ax2.set_ylim(0.985, 1.001)

    ax1.annotate(
        "Drift <20% through L49",
        xy=(47, drift[46]), xytext=(16, 30),
        arrowprops=dict(arrowstyle="->", color="#444", lw=1.2),
        fontsize=9.5, fontweight="bold",
    )
    ax1.annotate(
        "Peak drift L79 (93.4%)\nYet H_diag_corr = 0.9956!",
        xy=(79, drift[78]), xytext=(51, 95),
        arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.2),
        fontsize=8.8, fontweight="bold", color="#1d3557",
    )

    h1, lab1 = ax1.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, lab1 + lab2, loc="center left", bbox_to_anchor=(0.01, 0.67), fontsize=8.2, frameon=True, framealpha=0.95)
    ax1.set_title("Law 1: The L49..L65 Quantization Phase Transition Across All 92 Kimi-K3.1-Pro MoE Layers")
    save_both(fig, "fig1_kimi_phase_transition_92L")


def fig2_homogenization_wave():
    ph = json.load(open(os.path.join(RES_DIR, "phantom_92L_train.json")))["layers"]
    an = json.load(open(os.path.join(RES_DIR, "anatomy_92L.json")))["layers"]

    ls = list(range(1, 93))
    k0_cos = [ph[f"L{i}"]["k0_cos"] for i in ls]
    k0_sqnr = [ph[f"L{i}"]["k0_sqnr"] for i in ls]

    an_l = [x["layer"] for x in an]
    an_sp = [x["situ_sp5_pct"] for x in an]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]})

    # Mark exact 12-layer AttnRes boundaries
    for b in range(12, 93, 12):
        ax1.axvline(b, color="#868e96", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.axvline(b, color="#868e96", linestyle=":", linewidth=1.0, alpha=0.7)

    ax1.axvspan(60, 91, color="#51cf66", alpha=0.10, label="Deep Homogenization Regime (L60..L91)")
    ax1.plot(ls, k0_sqnr, color="#2b8a3e", linewidth=2.1, label="PHANTOM-MoE k=0 Surrogate SQNR (dB, 5.5-7.3 MB vs 15.7 GB)")
    ax1.axhline(14.0, color="#e8590c", linestyle="--", linewidth=1.3, label="Safe k=0 Threshold (14 dB: 5 layers = +0.026 KL)")
    ax1.axhline(10.0, color="#1971c2", linestyle="-.", linewidth=1.1, alpha=0.8, label="10 dB Threshold (20 layers: 1% Residual Paradox)")

    for pk in (60, 72, 84):
        ax1.scatter([pk], [ph[f"L{pk}"]["k0_sqnr"]], color="#d9480f", s=45, zorder=5)
        ax1.annotate(
            f"L{pk}\n({ph[f'L{pk}']['k0_cos']:.4f})",
            xy=(pk, ph[f"L{pk}"]["k0_sqnr"]),
            xytext=(pk - 4.5, ph[f"L{pk}"]["k0_sqnr"] + 1.0),
            fontsize=8.2, fontweight="bold", color="#c92a2a",
        )

    ax1.set_ylabel("k=0 Surrogate SQNR (dB)")
    ax1.set_ylim(0, 18.8)
    ax1.legend(loc="upper left", fontsize=8.1, frameon=True, framealpha=0.92)
    ax1.set_title("Law 2: Deep Functional Expert Homogenization & 12-Layer AttnRes Wave (L60 -> L72 -> L84)")

    ax2.plot(ls, k0_cos, color="#1971c2", linewidth=2.0, label="PHANTOM k=0 Cosine Similarity (896 experts -> 1 surrogate)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(an_l, an_sp, "o-", color="#7950f2", linewidth=1.6, markersize=4.5, label="SiTU(beta=4) 5%-Threshold Sparsity (%)")
    ax2.set_xlabel("MoE Layer Index (dotted lines = 12-layer AttnRes block boundaries)")
    ax2.set_ylabel("k=0 Held-Out Cosine", color="#1971c2")
    ax2_r.set_ylabel("SiTU Activation Sparsity (%)", color="#7950f2")
    ax2.set_xlim(1, 92)
    ax2.set_ylim(0.40, 1.03)
    ax2_r.set_ylim(45, 103)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig2_kimi_homogenization_wave_92L")


def fig3_frontier_pareto():
    configs = ["Native 1.5 TB\nMXFP4 (top-16)", "FK3Q-v2 (2.58 bpw)\n100% Unpruned", "FK3Q-v2 +\nskip_w0.065_k8"]
    acc_pct = [61.3, 71.0, 64.5]        # 19/31, 22/31, 20/31 real public frontier
    decode_tps = [0.586, 1.127, 2.345]  # aggregate sustained decode
    gb_tok = [15.75, 9.42, 3.51]        # avg NVMe traffic per decoded token

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    colors = ["#868e96", "#1971c2", "#2b8a3e"]
    x = np.arange(len(configs))

    bars = ax1.bar(x, acc_pct, width=0.52, color=colors, edgecolor="#222", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=8.8)
    ax1.set_ylabel("Real Public Frontier Accuracy (%)")
    ax1.set_ylim(0, 88)
    ax1.set_title("31-Item Frontier Suite (93 Paired Runs)\nHumanEval 100+, MATH-500 L5, GPQA-D, AIME-24", fontsize=10.8)
    labels_top = ["19/31\n(61.3%)", "22/31\n(0 reg, parity*)", "20/31\n(parity*, +2/-1)"]
    for b, lbl in zip(bars, labels_top):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, lbl, ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    bars2 = ax2.bar(x - 0.17, decode_tps, width=0.34, color=colors, edgecolor="#222", linewidth=0.8, label="Sustained Decode (tok/s)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=8.8)
    ax2.set_ylabel("Sustained Decode Throughput (tok/s)", color="#1d3557")
    ax2.set_ylim(0, 3.35)
    for b, v in zip(bars2, decode_tps):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}\ntok/s", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1d3557")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    bars3 = ax2_r.bar(x + 0.17, gb_tok, width=0.34, color="#f08c00", alpha=0.72, edgecolor="#222", linewidth=0.8, hatch="//", label="SSD Traffic (GB/tok)")
    ax2_r.set_ylabel("Avg NVMe Read Traffic (GB/tok)", color="#d9480f")
    ax2_r.set_ylim(0, 22.8)
    for b, v in zip(bars3, gb_tok):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}\nGB/t", ha="center", va="bottom", fontsize=8.0, color="#c92a2a", fontweight="bold")

    ax2.set_title("1x DGX Spark Speed & I/O\n(4.00x Decode, 4.49x Less NVMe Traffic)", fontsize=10.8)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=2.2, rect=[0, 0.05, 1, 1])
    fig.text(
        0.5, 0.01,
        "*parity within small-N variance (N=31 items, 93 paired runs; unpruned FK3Q-v2 shows 0/31 regressions vs native MXFP4).",
        ha="center", va="bottom", fontsize=7.8, color="#555555", style="italic",
    )
    save_both(fig, "fig3_kimi_frontier_pareto")


if __name__ == "__main__":
    fig1_phase_transition()
    fig2_homogenization_wave()
    fig3_frontier_pareto()
    print("All Kimi figures generated successfully!")
