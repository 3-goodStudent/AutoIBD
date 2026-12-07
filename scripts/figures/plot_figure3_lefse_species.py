"""Generate Figure 3 (Three-Way LEfSe Species Volcano Plots & Mutually Exclusive Biomarker Classes)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import FIG_MAIN_DIR, RES_DIR, fmt_species_label, save_fig


def main() -> None:
    df = pd.read_csv(RES_DIR / "diff_species_dedup.csv")
    fig = plt.figure(figsize=(12.6, 9.2))
    gs_out = fig.add_gridspec(2, 1, hspace=0.32)
    gs_top = gs_out[0].subgridspec(1, 2, wspace=0.22)
    gs_bot = gs_out[1].subgridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.58)
    axes_vol = [fig.add_subplot(gs_top[0, 0]), fig.add_subplot(gs_top[0, 1]), fig.add_subplot(gs_bot[0, 0])]
    ax_d = fig.add_subplot(gs_bot[0, 1])

    cd_sig = (df["CD_HC_fdr"] < 0.05) & (df["CD_HC_LDA"] > 2.0)
    uc_sig = (df["UC_HC_fdr"] < 0.05) & (df["UC_HC_LDA"] > 2.0)
    du_sig = (df["CD_UC_fdr"] < 0.05) & (df["CD_UC_LDA"] > 2.0)
    panels = [
        ("A", axes_vol[0], "CD_HC_signed_LDA", "CD_HC_LDA", "CD_HC_fdr", "CD", "HC",
         f"CD vs. HC LEfSe ({int(cd_sig.sum())} Sig, BH-FDR q < 0.05, LDA > 2.0)", "#c44536", "#2b7bba"),
        ("B", axes_vol[1], "UC_HC_signed_LDA", "UC_HC_LDA", "UC_HC_fdr", "UC", "HC",
         f"UC vs. HC LEfSe ({int(uc_sig.sum())} Sig, BH-FDR q < 0.05, LDA > 2.0)", "#e68a2e", "#2b7bba"),
        ("C", axes_vol[2], "CD_UC_signed_LDA", "CD_UC_LDA", "CD_UC_fdr", "CD", "UC",
         f"Direct CD vs. UC LEfSe ({int(du_sig.sum())} Sig, BH-FDR q < 0.05, LDA > 2.0)", "#c44536", "#e68a2e"),
    ]
    fdr_cut = -np.log10(0.05)

    for _, ax, s_col, l_col, f_col, g1, g2, title, col_pos, col_neg in panels:
        d = df[s_col].values
        lda_abs = df[l_col].values
        q = np.clip(df[f_col].values, 1e-50, 1.0)
        ylog = -np.log10(q)
        sig_pos = (q < 0.05) & (lda_abs > 2.0) & (d > 0)
        sig_neg = (q < 0.05) & (lda_abs > 2.0) & (d < 0)
        sub_ns = (lda_abs > 0) & (~(sig_pos | sig_neg))
        n_excl = len(df) - int(sig_pos.sum()) - int(sig_neg.sum())

        ax.scatter([], [], s=18, color="#cbd5e1", alpha=0.8, label=f"NS / Excluded (n={n_excl})")
        if sub_ns.any():
            ax.scatter(d[sub_ns], ylog[sub_ns], s=18, color="#cbd5e1", alpha=0.75, zorder=2)
        ax.scatter(d[sig_neg], ylog[sig_neg], s=26, color=col_neg, alpha=0.82, label=f"Higher in {g2} (n={int(sig_neg.sum())})", zorder=3)
        ax.scatter(d[sig_pos], ylog[sig_pos], s=26, color=col_pos, alpha=0.82, label=f"Higher in {g1} (n={int(sig_pos.sum())})", zorder=3)
        ax.axhline(fdr_cut, ls="--", lw=0.9, color="#475569")
        ax.axvline(2.0, ls="--", lw=0.85, color="#64748b")
        ax.axvline(-2.0, ls="--", lw=0.85, color="#64748b")
        ax.axvline(0.0, ls=":", lw=0.7, color="#94a3b8")

        df_tmp = df.copy()
        df_tmp["ylog"] = ylog
        df_tmp["score"] = df_tmp[l_col] * df_tmp["ylog"]
        ymax = max(ylog[sig_pos | sig_neg].max() * 1.22, 8.8)
        ax.set_ylim(-0.4, ymax)
        x_lim = max(lda_abs.max() * 1.18, 4.7)
        ax.set_xlim(-x_lim, x_lim)

        for side_df, ha, x_anchor, x_line_tip, top_frac, bot_frac in [
            (df_tmp[sig_pos].nlargest(5, "score"), "left", 0.16, 0.22, 0.68, 0.20),
            (df_tmp[sig_neg].nlargest(5, "score"), "right", -0.16, -0.22, 0.90, 0.34),
        ]:
            if side_df.empty:
                continue
            side_sorted = side_df.sort_values("ylog", ascending=False).reset_index(drop=True)
            ys = side_sorted["ylog"].values.copy()
            min_gap = ymax * 0.088
            hi_cap = min(ymax * top_frac, max(ys.max() + ymax * 0.04, ymax * bot_frac + min_gap * max(len(ys) - 1, 1)))
            targets = np.minimum(ys, hi_cap)
            for k_i in range(1, len(targets)):
                if targets[k_i - 1] - targets[k_i] < min_gap:
                    targets[k_i] = targets[k_i - 1] - min_gap
            floor_y = max(fdr_cut + ymax * 0.11, ymax * bot_frac)
            if targets[-1] < floor_y:
                targets = targets + (floor_y - targets[-1])
            for k_i, row in side_sorted.iterrows():
                ax.plot([row[s_col], x_line_tip], [row["ylog"], targets[k_i]], lw=0.60, color="#64748b", alpha=0.88, zorder=4)
                ax.text(x_anchor, targets[k_i], fmt_species_label(row["species"]), fontsize=6.15, ha=ha, va="center",
                        color="#0f172a", zorder=9, bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="none", alpha=0.96))

        ax.set_xlabel("LDA Score")
        ax.set_ylabel(r"$-\log_{10}(\mathrm{BH\text{-}FDR})$")
        ax.set_title(title, loc="center", fontsize=9.8, pad=4)
        ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper center", fontsize=7.3)

    # Panel D: Mutually exclusive significant LEfSe classes (n=163 significant)
    cls_order = [
        ("Shared_Depleted", "Shared Depleted (CD & UC < HC)", "#2b7bba"),
        ("Shared_Enriched", "Shared Enriched (CD & UC > HC)", "#7c3aed"),
        ("Direct_UC_Higher", "UC-Distinct (UC > CD, non-shared)", "#e68a2e"),
        ("Direct_CD_Higher", "CD-Distinct (CD > UC, non-shared)", "#c44536"),
        ("CD_vs_HC_only", "CD vs. HC only (NS in CD vs. UC)", "#fca5a5"),
        ("UC_vs_HC_only", "UC vs. HC only (NS in CD vs. UC)", "#fcd34d"),
        ("Opposite_Direction_not_CD_UC_LEfSe", "Divergent vs. HC (NS in CD vs. UC)", "#93c5fd"),
    ][::-1]
    counts = df["Biomarker_Class"].value_counts().to_dict()
    y_pos = np.arange(len(cls_order))
    vals = [counts.get(k, 0) for k, _, _ in cls_order]
    n_sig_tot = max(sum(vals), 1)
    ax_d.set_axisbelow(True)
    ax_d.grid(axis="x", ls=":", lw=0.5, color="#e2e8f0", zorder=0)
    ax_d.barh(y_pos, vals, color=[c for _, _, c in cls_order], height=0.62, edgecolor="#1e293b", linewidth=0.5, zorder=3)
    for yi, v in zip(y_pos, vals):
        ax_d.text(v + 1.0, yi, f"{v} ({v / n_sig_tot * 100:.1f}%)", va="center", ha="left", fontsize=7.9, fontweight="bold", zorder=4)
    ax_d.axhline(4.5, ls="--", lw=0.9, color="#64748b", alpha=0.7, zorder=2)
    ax_d.axhline(2.5, ls="--", lw=0.9, color="#64748b", alpha=0.7, zorder=2)
    n_shared_tot = counts.get("Shared_Depleted", 0) + counts.get("Shared_Enriched", 0)
    n_sub_tot = counts.get("Direct_UC_Higher", 0) + counts.get("Direct_CD_Higher", 0)
    ax_d.text(46.0, 5.02, f"Shared IBD: n = {n_shared_tot} ({n_shared_tot / n_sig_tot * 100:.1f}%)",
              va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1e3a8a",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#eff6ff", edgecolor="#93c5fd", lw=0.8), zorder=5)
    ax_d.text(46.0, 3.50, f"Subtype-Distinct: n = {n_sub_tot} ({n_sub_tot / n_sig_tot * 100:.1f}%)",
              va="center", ha="left", fontsize=7.6, fontweight="bold", color="#9a3412",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7ed", edgecolor="#fdba74", lw=0.8), zorder=5)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([lbl for _, lbl, _ in cls_order], fontsize=7.9)
    ax_d.set_xlim(0, max(vals) * 1.32)
    ax_d.set_xlabel(f"Number of Significant Species (n = {n_sig_tot})")
    ax_d.set_title("Mutually Exclusive LEfSe Biomarker Classes", loc="center", fontsize=9.8, pad=4)

    fig.canvas.draw()
    pA, pB, pC = axes_vol[0].get_position(), axes_vol[1].get_position(), axes_vol[2].get_position()
    x_left_3, x_mid_3 = max(pA.x0 - 0.048, 0.01), pB.x0 - 0.048
    y_top_3, y_bot_3 = pA.y1 + 0.025, pC.y1 + 0.025
    fig.text(x_left_3, y_top_3, "A", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig.text(x_mid_3, y_top_3, "B", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig.text(x_left_3, y_bot_3, "C", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig.text(x_mid_3, y_bot_3, "D", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")

    save_fig(fig, FIG_MAIN_DIR / "Figure 3.png", FIG_MAIN_DIR / "Figure 3.tif")
    print(f"Saved {FIG_MAIN_DIR / 'Figure 3.png'} and .tif")


if __name__ == "__main__":
    main()
