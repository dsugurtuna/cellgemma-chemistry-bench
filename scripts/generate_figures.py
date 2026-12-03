#!/usr/bin/env python3
"""Generate publication-quality summary figures from results/benchmark_summary.json.

Reproduces both figures embedded in README.md directly from the verified summary JSON:

    uv run --with matplotlib --with numpy python3 scripts/generate_figures.py
    # or with matplotlib + numpy installed:
    python3 scripts/generate_figures.py
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_PATH = os.path.join(ROOT, "results/benchmark_summary.json")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# DejaVu Sans guarantees complete Unicode glyph support (→, ≥, ≤, ×, Δ, é)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "text.color": "#0F172A",
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 220,
})

BLUE = "#1D4ED8"
TEAL = "#0F766E"
RED = "#DC2626"
AMBER = "#D97706"
ORANGE = "#EA580C"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"


def make_fig1_smiles(data: dict):
    """Figure 1: SMILES character-string fragility (8-drug Kekule + 16x16 retrieval audit)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.subplots_adjust(left=0.155, right=0.975, top=0.79, bottom=0.21, wspace=0.36)

    # --- Panel A: 8 Aromatic Drugs (RDKit vs Kekule @ 8,192 tokens) ---
    rows = sorted(data["smiles_canonicalization_audit"], key=lambda r: r["degradation"])
    labels = [r["condition"].replace(":", " : ") for r in rows]
    within_avg = [0.5 * (r["within_rdkit_arom"] + r["within_kekule"]) for r in rows]
    cross = [r["cross_rdkit_vs_kekule"] for r in rows]
    y = np.arange(len(rows))

    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)

    for i in range(len(rows)):
        ax1.plot(
            [cross[i], within_avg[i]],
            [y[i], y[i]],
            color="#FCA5A5",
            linewidth=3.4,
            zorder=2,
            solid_capstyle="round",
        )
        mid = 0.5 * (cross[i] + within_avg[i])
        drop = within_avg[i] - cross[i]
        if drop >= 0.15:
            ax1.text(
                mid,
                y[i] + 0.19,
                f"-{drop:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#B91C1C",
                fontweight="bold",
            )

    ax1.scatter(
        within_avg, y, color=BLUE, s=80, zorder=4,
        label="Within-format cosine (same SMILES style)"
    )
    ax1.scatter(
        cross, y, color=RED, s=78, zorder=4, marker="D",
        label="Cross-format cosine (RDKit aromatic vs. Kekulé)"
    )

    for i in range(len(rows)):
        ax1.text(
            within_avg[i] + 0.025, y[i], f"{within_avg[i]:+.2f}",
            va="center", ha="left", fontsize=8.3, color=BLUE, fontweight="bold"
        )
        if cross[i] >= 0.15:
            ax1.text(
                cross[i] - 0.028, y[i], f"{cross[i]:+.2f}",
                va="center", ha="right", fontsize=8.3, color=RED, fontweight="bold"
            )
        else:
            # Place below-right for near-zero values (Menadione +0.01, Sotorasib +0.06)
            ax1.text(
                cross[i] + 0.025, y[i] - 0.28, f"{cross[i]:+.2f}",
                va="center", ha="left", fontsize=8.2, color=RED, fontweight="bold"
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0)
    ax1.set_xlim(-0.06, 1.04)
    ax1.set_ylim(-0.65, len(rows) - 0.15)
    ax1.set_xlabel("Stage-1 Residual Cosine Similarity (8,192 tok, T = 0.7, 3 seeds)")
    ax1.set_title("A. Same Molecule, Different SMILES Format (8/8 Drugs Drop)", loc="left", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Clean callout in empty bottom-left space (x: 0.0..0.4, y: 0..1.5 has zero points)
    mean_w = sum(within_avg) / len(within_avg)
    mean_c = sum(cross) / len(cross)
    ax1.text(
        0.025, 0.055,
        f"Mean: {mean_w:+.3f} → {mean_c:+.3f}\nDrop: -{mean_w - mean_c:.3f} (Wilcoxon p = 0.0078)",
        transform=ax1.transAxes, va="bottom", ha="left", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#FEF2F2", edgecolor="#FECACA", linewidth=0.9),
        color="#7F1D1D", fontweight="bold"
    )

    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.155), ncol=2,
        frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.4
    )

    # --- Panel B: 16x16 FDA Oncology Retrieval Audit (v2.1) ---
    aud = data["smiles_16x16_enumeration_and_name_audit"]
    items = [
        ("Blinded RDKit\nCanonical SMILES\n(no drug name)", aud["named_vs_blind_rdkit"], TEAL),
        ("Blinded Kekulé\nSMILES\n(PubChem / EmeraldBay)", aud["blind_rdkit_vs_blind_kekule"], AMBER),
        ("Random-Atom-Order\nAromatic SMILES\n(valid RDKit aromatic)", aud["blind_rdkit_vs_blind_random"], ORANGE),
        ("Drug Name Only\n(no SMILES)", aud["named_vs_name_only"], RED),
    ]
    yb = np.arange(len(items))[::-1]
    vals = [it[1]["top1_of_16"] for it in items]
    colors = [it[2] for it in items]

    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    bars = ax2.barh(yb, vals, height=0.55, color=colors, alpha=0.92, edgecolor="none", zorder=3)

    for bar, (_, st, _) in zip(bars, items):
        v = st["top1_of_16"]
        auroc = st["auroc"]
        cos = st["same_drug_cos"]
        ax2.text(
            v + 0.45,
            bar.get_y() + bar.get_height() / 2,
            f"{v}/16  (AUROC {auroc:.3f}, cos {cos:+.2f})",
            va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A"
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.9)
    ax2.set_xlim(0, 29.5)
    ax2.set_xticks([0, 4, 8, 12, 16])
    ax2.set_xticklabels(["0/16", "4/16", "8/16", "12/16", "16/16"])
    ax2.axvline(16, color=SLATE, linestyle=":", linewidth=1.1, zorder=1)
    ax2.set_xlabel("Top-1 Drug Retrieval vs. Canonical Named Reference (A549)")
    ax2.set_title("B. 16×16 FDA Oncology Retrieval Audit", loc="left", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Place takeaway banner cleanly underneath Panel B x-axis (matches Panel A legend height)
    ax2.text(
        0.46, -0.225,
        "100% SMILES-grounded (0/16 name-only), not atom-order invariant (3/16 random).",
        transform=ax2.transAxes, va="center", ha="center", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.40", facecolor=LIGHT_BG, edgecolor="#CBD5E1", linewidth=0.9),
        color="#334155"
    )

    fig.suptitle(
        "CellGemma (google/cellgemma-e4b): Exact RDKit Canonical Aromatic SMILES Is Required",
        fontsize=13.8, fontweight="bold", y=0.955, color="#0F172A"
    )
    fig.text(
        0.5, 0.892,
        "PubChem & EmeraldBay default Kekulé SMILES and randomized-atom-order aromatic SMILES silently degrade Stage-1 predictions.",
        ha="center", fontsize=9.9, color="#475569"
    )
    fig.text(
        0.015, 0.018,
        "Source: github.com/dsugurtuna/cellgemma-chemistry-bench (v2.1, reproducible from raw outputs in <1s via Python stdlib)",
        fontsize=8.0, color="#64748B"
    )

    out = os.path.join(FIG_DIR, "fig1_smiles_fragility.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_decoder(data: dict):
    """Figure 2: Stage-2 ExpressionDecoder sign inversion & Norman 2019 sign-clamp recovery."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.08, 1.05]}
    )
    fig.subplots_adjust(left=0.072, right=0.975, top=0.79, bottom=0.22, wspace=0.38)

    # --- Panel A: Norman 2019 (n=131 pairs) Token Cutoff Curve ---
    curve = data["norman_8192_cutoff_curve"]
    caps = ["256", "512", "1024", "2048", "3072", "4096", "6144", "8192"]
    x = np.arange(len(caps))
    std_vals = [curve[c]["pearson_all"] for c in caps]
    clm_vals = [curve[c]["pearson_all_monotone_clamp"] for c in caps]
    top200_vals = [curve[c]["pearson_top200"] for c in caps]

    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)

    ax1.fill_between(
        x, std_vals, clm_vals, color="#BBF7D0", alpha=0.55, zorder=2,
        label="Free gain from 1-line sign clamp"
    )
    ax1.plot(
        x, clm_vals, color=TEAL, marker="o", linewidth=2.6, markersize=6.6, zorder=4,
        label="Sign-clamped decoder (+GENE ≥ 0, -GENE ≤ 0)"
    )
    ax1.plot(
        x, std_vals, color=RED, marker="s", linewidth=2.4, markersize=6.0, zorder=4,
        label="Official ExpressionDecoder (unclamped)"
    )
    ax1.plot(
        x, top200_vals, color=BLUE, marker="^", linestyle="--", linewidth=1.8, markersize=5.6, zorder=3,
        label="Top-200 true DEG Pearson Δ (reference)"
    )

    ax1.annotate(
        "+0.5811 (+0.043)", xy=(0, clm_vals[0]), xytext=(0.45, 0.617),
        fontsize=8.5, fontweight="bold", color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2)
    )
    ax1.annotate(
        "+0.5560 (+0.054)", xy=(7, clm_vals[-1]), xytext=(4.85, 0.602),
        fontsize=8.5, fontweight="bold", color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2)
    )
    ax1.text(0.0, std_vals[0] - 0.017, f"{std_vals[0]:+.4f}", ha="center", va="top", fontsize=8.4, color=RED, fontweight="bold")
    ax1.text(7.0, std_vals[-1] - 0.014, f"{std_vals[-1]:+.4f}", ha="right", va="top", fontsize=8.4, color=RED, fontweight="bold")
    ax1.text(7.0, top200_vals[-1] + 0.010, f"{top200_vals[-1]:+.4f}", ha="right", va="bottom", fontsize=8.4, color=BLUE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(c):,}" for c in caps], fontsize=8.9)
    ax1.set_xlim(-0.35, 7.35)
    ax1.set_ylim(0.465, 0.715)
    ax1.set_xlabel("Generation Token Cutoff (≤ K tokens)")
    ax1.set_ylabel("Wet-Lab Pearson Δ (Norman 2019, n = 131 pairs)")
    ax1.set_title("A. 1-Line Sign Clamp Lifts All-Gene Wet-Lab Pearson Δ", loc="left", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.155), ncol=2,
        frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.1
    )

    # --- Panel B: Prevalence of Sign Inversion & 8,192-Token EOS Runaway ---
    nat = data["natural_eos_decoder_sign_inversion"]
    short = data["short_seq_n_calibration_48pairs"]
    eos = data["eos_8192_and_tail_inversion"]

    # Two cleanly separated vertical blocks with dedicated header rows (zero overlap)
    top_group = [
        ("Short 256-tok Norman\n(all emitted genes inverted)", short["pct_genes_inverted_rawN"], "#991B1B", ""),
        ("Natural-EOS Runs (n=601)\n+GENE decoded < 0", nat["pct_up_genes_negative"], RED, ""),
        ("Natural-EOS Runs (n=601)\n-GENE decoded > 0", nat["pct_down_genes_positive"], ORANGE, ""),
        ("Natural-EOS Runs (n=601)\n|Residual| L1 mass inverted", nat["pct_l1_residual_mass_inverted"], AMBER, ""),
    ]
    bot_group = [
        ("EmeraldBay 2-Drug (n=140)\nHit 8,192 cap w/o EOS", eos["S3_eb20"]["pct_capped_8192"], BLUE, "  (max flip +0.391)"),
        ("Norman CRISPRa (n=491)\nHit 8,192 cap w/o EOS", eos["S4_norman8k"]["pct_capped_8192"], "#2563EB", "  (max flip +0.601)"),
        ("Tahoe / SciPlex (n=93)\nHit 8,192 cap w/o EOS", eos["S1_chem_v2"]["pct_capped_8192"], "#60A5FA", "  (max flip +0.150)"),
    ]

    y_top = [7.0, 6.0, 5.0, 4.0]
    y_bot = [2.0, 1.0, 0.0]

    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)

    for yi, (lbl, val, col, note) in zip(y_top, top_group):
        ax2.barh(yi, val, height=0.62, color=col, alpha=0.92, zorder=3)
        ax2.text(val + 1.1, yi, f"{val:.1f}%{note}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A")

    for yi, (lbl, val, col, note) in zip(y_bot, bot_group):
        ax2.barh(yi, val, height=0.62, color=col, alpha=0.92, zorder=3)
        ax2.text(val + 1.1, yi, f"{val:.1f}%{note}", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#0F172A")

    # Section headers in their own clean whitespace rows
    ax2.text(0.5, 7.68, "STAGE-2 SIGN INVERSION (NORMAL EOS & SHORT OUTPUTS)", va="bottom", ha="left",
             fontsize=8.2, fontweight="bold", color="#991B1B")
    ax2.axhline(3.22, color="#CBD5E1", linestyle="-", linewidth=1.0, zorder=2)
    ax2.text(0.5, 2.66, "8,192-TOKEN RUNAWAY WITHOUT <eos> / <turn|>", va="bottom", ha="left",
             fontsize=8.2, fontweight="bold", color="#1D4ED8")

    ax2.set_yticks(y_top + y_bot)
    ax2.set_yticklabels([m[0] for m in top_group] + [m[0] for m in bot_group], fontsize=8.4)
    ax2.set_xlim(0, 74)
    ax2.set_ylim(-0.65, 8.25)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("B. Sign Inversion Happens Even on Normal EOS Runs", loc="left", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(
        0.5, -0.225,
        "1-line guard: deltas[is_up == 1].clamp_(min=0); deltas[is_up == 0].clamp_(max=0)",
        transform=ax2.transAxes, va="center", ha="center", fontsize=8.2, family="monospace",
        bbox=dict(boxstyle="round,pad=0.40", facecolor=LIGHT_BG, edgecolor="#CBD5E1", linewidth=0.9),
        color="#0F172A"
    )

    fig.suptitle(
        "Stage-2 ExpressionDecoder Sign Inversion & 8,192-Token EOS Runaway (772 GPU Runs)",
        fontsize=13.8, fontweight="bold", y=0.955, color="#0F172A"
    )
    fig.text(
        0.5, 0.892,
        "Unconstrained MLP outputs flip residual signs on normal EOS runs (50.8% of +GENE < 0), short lists (58.7%), and 8,192-token tails.",
        ha="center", fontsize=9.8, color="#475569"
    )
    fig.text(
        0.015, 0.018,
        "Source: github.com/dsugurtuna/cellgemma-chemistry-bench (single-pass greedy Norman 2019 Perturb-seq vs. official README reconstruct())",
        fontsize=8.0, color="#64748B"
    )

    out = os.path.join(FIG_DIR, "fig2_decoder_sign_clamp.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        data = json.load(f)
    make_fig1_smiles(data)
    make_fig2_decoder(data)


if __name__ == "__main__":
    main()
