"""Generate Figure 5 (MetaCyc Pathway Bray-Curtis PCoA + Top 20 Direct CD vs. UC LEfSe Pathways)."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from _common import (
    FIG_MAIN_DIR,
    GRP_PALETTE,
    RES_DIR,
    add_confidence_ellipse,
    add_panel_label,
    fmt2,
    fmt_perm_p,
    fmt_r2,
    fmt_sig_stars,
    load_pathways_and_meta,
    load_script_module,
    save_fig,
)


def main() -> None:
    meta_pw, X_pw = load_pathways_and_meta()
    y_pw = meta_pw["Host_disease"]
    s2_mod = load_script_module("autoibd_s2", "02_statistical_and_network_analysis.py")

    bc_pw = np.nan_to_num(squareform(pdist(X_pw.values, metric="braycurtis")), nan=0.0)
    r2_all, f_all, p_all = s2_mod.permanova(bc_pw, y_pw.values, n_perm=999, seed=42)
    pair_perm = {}
    for g1, g2 in [("CD", "HC"), ("UC", "HC"), ("CD", "UC")]:
        m = y_pw.isin([g1, g2]).values
        r2p, fp, pp = s2_mod.permanova(bc_pw[np.ix_(m, m)], y_pw.values[m], n_perm=999, seed=42)
        pair_perm[f"{g1}_vs_{g2}"] = {"R2": r2p, "F": fp, "P": pp, "N": int(m.sum())}

    D2 = bc_pw ** 2
    G_mat = -0.5 * (D2 - D2.mean(axis=1, keepdims=True) - D2.mean(axis=0, keepdims=True) + D2.mean())
    eigvals, eigvecs = np.linalg.eigh(G_mat)
    idx_desc = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx_desc], eigvecs[:, idx_desc]
    pos_eig = eigvals[eigvals > 0]
    pc_pct = pos_eig[:2] / pos_eig.sum() * 100.0
    coords = eigvecs[:, :2] * np.sqrt(np.maximum(eigvals[:2], 0))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 5.6), gridspec_kw={"width_ratios": [0.95, 1.15], "wspace": 0.68})
    for g in ["HC", "UC", "CD"]:
        m = (y_pw == g).values
        ax_a.scatter(coords[m, 0], coords[m, 1], s=15, alpha=0.55, color=GRP_PALETTE[g], label=g)
        add_confidence_ellipse(ax_a, coords[m, 0], coords[m, 1], GRP_PALETTE[g], n_std=1.5)
        ax_a.scatter([coords[m, 0].mean()], [coords[m, 1].mean()], s=78, marker="D", color=GRP_PALETTE[g], edgecolor="black", linewidth=1.0, zorder=5)
    y5min, y5max = ax_a.get_ylim()
    ax_a.set_ylim(y5min - 0.06 * (y5max - y5min), y5max + 0.16 * (y5max - y5min))
    ax_a.set_xlabel(f"PCoA1 ({pc_pct[0]:.2f}% variance)")
    ax_a.set_ylabel(f"PCoA2 ({pc_pct[1]:.2f}% variance)")
    ax_a.set_title("MetaCyc Pathway Bray–Curtis PCoA", loc="center", fontsize=9.8, pad=4)
    add_panel_label(ax_a, "A", x=-0.13, y=1.06)
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", loc="upper left",
                fontsize=7.8, labelspacing=0.22, handletextpad=0.35, borderpad=0.28, handlelength=1.0).set_zorder(10)
    ax_a.text(0.03, 0.04,
              f"Overall PERMANOVA: R² = {fmt_r2(r2_all)}, F = {fmt2(f_all)}, {fmt_perm_p(p_all)}\n"
              f"CD vs. HC: R² = {fmt_r2(pair_perm['CD_vs_HC']['R2'])}, {fmt_perm_p(pair_perm['CD_vs_HC']['P'])}\n"
              f"UC vs. HC: R² = {fmt_r2(pair_perm['UC_vs_HC']['R2'])}, {fmt_perm_p(pair_perm['UC_vs_HC']['P'])}\n"
              f"CD vs. UC: R² = {fmt_r2(pair_perm['CD_vs_UC']['R2'])}, {fmt_perm_p(pair_perm['CD_vs_UC']['P'])}",
              transform=ax_a.transAxes, fontsize=7.4, bbox=dict(boxstyle="round", facecolor="#f8fafc", edgecolor="#cbd5e1"), zorder=10)

    diff_pw = pd.read_csv(RES_DIR / "diff_pathways_dedup.csv")
    sig_pw = diff_pw[(diff_pw["CD_UC_fdr"] < 0.05) & (diff_pw["CD_UC_LDA"] > 2.0)].copy()
    top_cd_pw = sig_pw[sig_pw["CD_UC_Enriched"] == "CD"].nlargest(10, "CD_UC_LDA")
    top_uc_pw = sig_pw[sig_pw["CD_UC_Enriched"] == "UC"].nlargest(10, "CD_UC_LDA")
    comb_pw = pd.concat([top_uc_pw.iloc[::-1], top_cd_pw.iloc[::-1]], ignore_index=True)

    def clean_pw_name(s: str) -> str:
        s = str(s).replace("superpathway of ", "superpathway: ")
        if len(s) > 46:
            cut = s[:44].rfind(" ")
            return s[: (cut if cut > 22 else 44)] + "..."
        return s

    y_pos = np.arange(len(comb_pw))
    d_pw = comb_pw["CD_UC_signed_LDA"].values
    fdr_pw = comb_pw["CD_UC_fdr"].values
    ax_b.barh(y_pos, d_pw, color=["#c44536" if v > 0 else "#e68a2e" for v in d_pw], height=0.65, alpha=0.88)
    ax_b.axvline(0, color="#334155", lw=1.0)
    ax_b.axhline(9.5, color="#94a3b8", lw=0.9, ls="--")
    for yi, dv, fdrv in zip(y_pos, d_pw, fdr_pw):
        ax_b.text(dv + (0.08 if dv >= 0 else -0.08), yi, fmt_sig_stars(fdrv), va="center", ha="left" if dv >= 0 else "right", fontsize=8.0, fontweight="bold", color="#111827")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([clean_pw_name(x) for x in comb_pw["pathway"]], fontsize=7.1)
    max_lda = max(float(np.abs(d_pw).max()) + 0.78, 4.0)
    ax_b.set_xlim(-max_lda, max_lda)
    ax_b.set_xlabel("LDA Score")
    ax_b.set_title("Top 20 Direct CD vs. UC LEfSe Pathways", loc="center", fontsize=9.8, pad=4)
    add_panel_label(ax_b, "B", x=-0.04, y=1.06)

    with open(RES_DIR / "pathway_permanova.json", "w") as f:
        json.dump(
            {
                "n_subjects": int(len(X_pw)),
                "n_pathways": int(X_pw.shape[1]),
                "pcoa_var_pct": [float(pc_pct[0]), float(pc_pct[1])],
                "overall": {"R2": r2_all, "F": f_all, "P": p_all},
                "pairwise": pair_perm,
            },
            f,
            indent=2,
        )

    save_fig(fig, FIG_MAIN_DIR / "Figure 5.png", FIG_MAIN_DIR / "Figure 5.tif")
    print(f"Saved {FIG_MAIN_DIR / 'Figure 5.png'} and .tif | PERMANOVA R2={r2_all:.4f}, F={f_all:.2f}, P={p_all:.4f}")


if __name__ == "__main__":
    main()
