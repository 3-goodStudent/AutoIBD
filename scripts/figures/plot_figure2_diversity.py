"""Generate Figure 2 (Top 15 Species Composition, Alpha Diversity, Bray-Curtis NMDS & PCoA)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS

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
    fmt_species_label,
    load_species_and_meta,
    save_fig,
)


def main() -> None:
    meta, X_all, _ = load_species_and_meta()
    y = meta["Host_disease"]

    fig = plt.figure(figsize=(12.6, 9.2))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.0], hspace=0.34)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[0.58, 1.50], wspace=0.70)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.25)

    # Panel A: Top 15 species stacked relative abundance across HC, UC, CD
    ax_a = fig.add_subplot(gs_top[0, 0])
    rel = X_all.div(X_all.sum(axis=1).replace(0, 1.0), axis=0) * 100.0
    mean_by_grp = rel.groupby(y).mean().loc[["HC", "UC", "CD"]]
    top15 = rel.mean(axis=0).sort_values(ascending=False).head(15).index.tolist()
    plot_df = mean_by_grp[top15].copy()
    plot_df["Other_species"] = 100.0 - plot_df.sum(axis=1)
    colors_a = list(plt.cm.tab20(np.linspace(0, 0.95, 15))) + ["#cbd5e1"]
    bottom = np.zeros(3)
    x_pos = np.arange(3)
    for col, col_c in zip(plot_df.columns, colors_a):
        vals = plot_df[col].values
        ax_a.bar(x_pos, vals, bottom=bottom, width=0.64, color=col_c, edgecolor="white", linewidth=0.5, label=fmt_species_label(col))
        bottom += vals
    ax_a.set_xlim(-0.55, 2.55)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(["HC", "UC", "CD"], fontsize=8.4)
    ax_a.set_ylabel("Mean Relative Abundance (%)")
    ax_a.set_ylim(0, 102)
    ax_a.set_title("Top 15 Species Composition", loc="center", pad=4)
    add_panel_label(ax_a, "A", x=-0.18, y=1.06)
    ax_a.legend(bbox_to_anchor=(1.03, 1.0), loc="upper left", frameon=False, fontsize=6.85, ncol=1, labelspacing=0.40)

    # Panel B: Alpha diversity boxplots
    gs_b = gs_top[0, 1].subgridspec(1, 3, wspace=0.38)
    div_summary = pd.read_csv(RES_DIR / "diversity_summary.csv").set_index("Metric")
    rel_f = X_all.div(X_all.sum(axis=1).replace(0, 1.0), axis=0)
    div_vals = {
        "Shannon": -np.sum(np.where(rel_f > 0, rel_f * np.log(rel_f.replace(0, 1.0)), 0.0), axis=1),
        "Simpson": 1.0 - np.sum(rel_f.values ** 2, axis=1),
        "InvSimpson": 1.0 / np.maximum(np.sum(rel_f.values ** 2, axis=1), 1e-12),
    }
    rng = np.random.default_rng(42)

    for idx_m, met in enumerate(["Shannon", "Simpson", "InvSimpson"]):
        ax_m = fig.add_subplot(gs_b[0, idx_m])
        vals = pd.Series(div_vals[met], index=X_all.index)
        order = ["HC", "UC", "CD"]
        bp = ax_m.boxplot([vals.loc[y == g].values for g in order], positions=[0, 1, 2], widths=0.52,
                          patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.4),
                          whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0))
        for patch, g in zip(bp["boxes"], order):
            patch.set_facecolor(GRP_PALETTE[g])
            patch.set_alpha(0.55)
            patch.set_edgecolor(GRP_PALETTE[g])
        for xi, g in enumerate(order):
            yv = vals.loc[y == g].values
            ax_m.scatter(xi + rng.uniform(-0.15, 0.15, size=len(yv)), yv, s=6, color=GRP_PALETTE[g], alpha=0.45, edgecolors="none")

        ymax, ymin = float(np.max(vals)), float(np.min(vals))
        span = max(ymax - ymin, 0.1)
        row_d = div_summary.loc[met]
        for step_k, (x1, x2, qv) in enumerate([(0, 1, row_d["UC_vs_HC_q"]), (1, 2, row_d["CD_vs_UC_q"]), (0, 2, row_d["CD_vs_HC_q"])]):
            yk = ymax + span * (0.055 + step_k * 0.095)
            h_br = span * 0.022
            ax_m.plot([x1, x1, x2, x2], [yk, yk + h_br, yk + h_br, yk], lw=0.95, color="#333333")
            ax_m.text((x1 + x2) / 2, yk + h_br + span * 0.004, fmt_sig_stars(qv), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#111827")
        ax_m.set_ylim(ymin - span * 0.05, ymax + span * 0.37)
        ax_m.set_xticks([0, 1, 2])
        ax_m.set_xticklabels(order, fontsize=8.4)
        ax_m.set_ylabel(met if met != "InvSimpson" else "Inverse Simpson")
        if idx_m == 0:
            add_panel_label(ax_m, "B", x=-0.22, y=1.06)
        if idx_m == 1:
            ax_m.set_title("Alpha Diversity (BH-FDR)", loc="center", pad=5)

    # Panel C: Bray-Curtis NMDS
    ax_c = fig.add_subplot(gs_bot[0, 0])
    W = np.sqrt(X_all.values)
    W = W / np.maximum(W.max(axis=0, keepdims=True), 1e-12)
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    bc_w = np.nan_to_num(squareform(pdist(W, metric="braycurtis")), nan=0.0)
    D2_w = bc_w ** 2
    G_w = -0.5 * (D2_w - D2_w.mean(axis=1, keepdims=True) - D2_w.mean(axis=0, keepdims=True) + D2_w.mean())
    ev_w, evec_w = np.linalg.eigh(G_w)
    init_pcoa = evec_w[:, ::-1][:, :2] * np.sqrt(np.maximum(ev_w[::-1][:2], 1e-12))
    mds = MDS(n_components=2, metric=False, dissimilarity="precomputed", n_init=1, max_iter=500, eps=1e-6, normalized_stress=True, random_state=42)
    nmds_coords = mds.fit_transform(bc_w, init=init_pcoa)
    for g in ["HC", "UC", "CD"]:
        m = (y == g).values
        ax_c.scatter(nmds_coords[m, 0], nmds_coords[m, 1], s=16, alpha=0.55, color=GRP_PALETTE[g], label=g)
        add_confidence_ellipse(ax_c, nmds_coords[m, 0], nmds_coords[m, 1], GRP_PALETTE[g], n_std=1.5)
        ax_c.scatter([nmds_coords[m, 0].mean()], [nmds_coords[m, 1].mean()], s=80, marker="D", color=GRP_PALETTE[g], edgecolor="black", linewidth=1.0, zorder=5)
    yc_min, yc_max = ax_c.get_ylim()
    ax_c.set_ylim(yc_min - 0.05 * (yc_max - yc_min), yc_max + 0.08 * (yc_max - yc_min))
    ax_c.set_xlabel("NMDS1")
    ax_c.set_ylabel("NMDS2")
    ax_c.set_title("Species Bray–Curtis NMDS", loc="center", pad=4)
    add_panel_label(ax_c, "C", x=-0.10, y=1.06)
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", loc="upper left", fontsize=8.0, labelspacing=0.22, handletextpad=0.35, borderpad=0.28, handlelength=1.0).set_zorder(10)
    ax_c.text(0.03, 0.04, f"Stress = {fmt2(mds.stress_)}", transform=ax_c.transAxes, fontsize=8.2, bbox=dict(boxstyle="round", facecolor="#f8fafc", edgecolor="#cbd5e1"), zorder=10)

    # Panel D: Bray-Curtis PCoA + PERMANOVA
    ax_d = fig.add_subplot(gs_bot[0, 1])
    bc_dist = np.nan_to_num(squareform(pdist(X_all.values, metric="braycurtis")), nan=0.0)
    D2 = bc_dist ** 2
    G_mat = -0.5 * (D2 - D2.mean(axis=1, keepdims=True) - D2.mean(axis=0, keepdims=True) + D2.mean())
    eigvals, eigvecs = np.linalg.eigh(G_mat)
    idx_desc = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx_desc], eigvecs[:, idx_desc]
    pos_eig = eigvals[eigvals > 0]
    pc_pct = pos_eig[:2] / pos_eig.sum() * 100.0
    coords = eigvecs[:, :2] * np.sqrt(np.maximum(eigvals[:2], 0))

    for g in ["HC", "UC", "CD"]:
        m = (y == g).values
        ax_d.scatter(coords[m, 0], coords[m, 1], s=16, alpha=0.55, color=GRP_PALETTE[g], label=g)
        add_confidence_ellipse(ax_d, coords[m, 0], coords[m, 1], GRP_PALETTE[g], n_std=1.5)
        ax_d.scatter([coords[m, 0].mean()], [coords[m, 1].mean()], s=80, marker="D", color=GRP_PALETTE[g], edgecolor="black", linewidth=1.0, zorder=5)
    yd_min, yd_max = ax_d.get_ylim()
    ax_d.set_ylim(yd_min - 0.08 * (yd_max - yd_min), yd_max + 0.24 * (yd_max - yd_min))
    bp_df = pd.read_csv(RES_DIR / "batch_permanova.csv").set_index("Metric_Factor")
    dis_r2, dis_f, dis_p = bp_df.loc["BrayCurtis_Raw_HostDisease", ["R2", "Pseudo_F", "P_value"]]
    ax_d.set_xlabel(f"PCoA1 ({pc_pct[0]:.2f}% variance)")
    ax_d.set_ylabel(f"PCoA2 ({pc_pct[1]:.2f}% variance)")
    ax_d.set_title("Species Bray–Curtis PCoA", loc="center", pad=4)
    add_panel_label(ax_d, "D", x=-0.12, y=1.06)
    ax_d.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", loc="upper left", fontsize=8.0, labelspacing=0.22, handletextpad=0.35, borderpad=0.28, handlelength=1.0).set_zorder(10)
    ax_d.text(0.03, 0.04, f"PERMANOVA (Disease)\nR² = {fmt_r2(dis_r2)}, F = {dis_f:.2f}, {fmt_perm_p(dis_p)}",
              transform=ax_d.transAxes, fontsize=8.2, bbox=dict(boxstyle="round", facecolor="#f8fafc", edgecolor="#cbd5e1"), zorder=10)

    save_fig(fig, FIG_MAIN_DIR / "Figure 2.png", FIG_MAIN_DIR / "Figure 2.tif")
    print(f"Saved {FIG_MAIN_DIR / 'Figure 2.png'} and .tif")


if __name__ == "__main__":
    main()
