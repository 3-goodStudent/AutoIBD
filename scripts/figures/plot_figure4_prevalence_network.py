"""Generate Figure 4 (Top 24 Direct Subtype Markers & 6-Cohort Prevalence + CD/UC Co-Occurrence Networks)."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from _common import FIG_MAIN_DIR, RES_DIR, fmt2, fmt_species_label, load_species_and_meta, save_fig


def main() -> None:
    meta, X_prev, _ = load_species_and_meta()
    df_sp = pd.read_csv(RES_DIR / "diff_species_dedup.csv")
    prev_df = pd.read_csv(RES_DIR / "species_prevalence_by_cohort.csv").set_index("species")
    with open(RES_DIR / "network_metrics.json") as f:
        net_json = json.load(f)

    fig = plt.figure(figsize=(12.8, 9.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 1.0], wspace=0.22, bottom=0.085, top=0.945)

    # Panel A: Top 24 Direct CD vs UC Markers + 6-Cohort Prevalence Heatmap
    gs_a = gs[0, 0].subgridspec(1, 2, width_ratios=[1.0, 1.32], wspace=0.09)
    ax_lol = fig.add_subplot(gs_a[0, 0])
    ax_hm = fig.add_subplot(gs_a[0, 1])

    top_cd = df_sp[df_sp["Biomarker_Class"] == "Direct_CD_Higher"].sort_values("CD_UC_signed_LDA", ascending=False).head(12)
    top_uc = df_sp[df_sp["Biomarker_Class"] == "Direct_UC_Higher"].sort_values("CD_UC_signed_LDA", ascending=True).head(12)
    comb = pd.concat([top_uc.iloc[::-1], top_cd.iloc[::-1]], ignore_index=True)

    y_idx = np.arange(len(comb))
    dvals = comb["CD_UC_signed_LDA"].values
    c_lol = ["#c44536" if v > 0 else "#e68a2e" for v in dvals]
    ax_lol.hlines(y_idx, 0, dvals, color=c_lol, lw=1.8)
    ax_lol.scatter(dvals, y_idx, color=c_lol, s=38, zorder=3)
    ax_lol.axvline(0, color="#334155", lw=1.0)
    ax_lol.axhline(len(top_uc) - 0.5, color="#94a3b8", lw=0.9, ls="--")
    ax_lol.set_yticks(y_idx)
    ax_lol.set_yticklabels([fmt_species_label(s) for s in comb["species"]], fontsize=7.4)
    ax_lol.set_xlabel("LDA Score", fontsize=8.6)
    lim_x = max(np.abs(dvals).max() * 1.15, 4.2)
    ax_lol.set_xlim(-lim_x, lim_x)
    ax_lol.set_ylim(-0.7, len(comb) - 0.3)
    ax_lol.set_title("Top 24 Direct CD vs. UC Markers", loc="center", fontsize=9.2, pad=4)

    hm_cols = [
        "PRJNA429990_CD_prev", "PRJNA429990_UC_prev", "PRJEB15371_CD_prev",
        "PRJNA400072_CD_prev", "PRJNA400072_UC_prev", "PRJNA398089_CD_prev", "PRJNA398089_UC_prev",
        "PRJEB1220_CD_prev", "PRJEB1220_UC_prev", "PRJNA389280_CD_prev", "PRJNA389280_UC_prev",
    ]
    hm_labels = [
        "PRJNA429990 CD", "PRJNA429990 UC", "PRJEB15371 CD",
        "PRJNA400072 CD", "PRJNA400072 UC", "PRJNA398089 CD", "PRJNA398089 UC",
        "PRJEB1220 CD", "PRJEB1220 UC", "PRJNA389280 CD", "PRJNA389280 UC",
    ]
    mat = prev_df.loc[comb["species"], hm_cols].values * 100.0
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#e2e8f0")
    im = ax_hm.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=100, origin="lower")
    ax_hm.set_xticks(np.arange(len(hm_cols)))
    ax_hm.set_xticklabels(hm_labels, rotation=45, ha="right", fontsize=6.2)
    ax_hm.set_yticks(y_idx)
    ax_hm.set_yticklabels([])
    ax_hm.axhline(len(top_uc) - 0.5, color="#475569", lw=0.9, ls="--")
    for x_sep in [1.5, 2.5, 4.5, 6.5, 8.5]:
        ax_hm.axvline(x_sep, color="white", lw=1.2)
    ax_hm.set_title("Cohort Prevalence (%) in CD & UC", loc="center", fontsize=9.4, pad=4)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.038, pad=0.02)
    cbar.set_label("Prevalence (%)", fontsize=8.0)

    # Panels B & C: CD and UC Spearman Co-Occurrence Networks
    gs_right = gs[0, 1].subgridspec(2, 1, hspace=0.14)
    y = meta["Host_disease"]
    cls_map = df_sp.set_index("species")["Biomarker_Class"].to_dict()
    cd_cand = df_sp.loc[(df_sp["CD_HC_fdr"] < 0.05) & (df_sp["CD_HC_LDA"] > 2.0), "species"].tolist()
    uc_cand = df_sp.loc[(df_sp["UC_HC_fdr"] < 0.05) & (df_sp["UC_HC_LDA"] > 2.0), "species"].tolist()
    net_specs = [
        ("B", fig.add_subplot(gs_right[0, 0]), "CD", cd_cand, net_json["CD"], r"CD Co-Occurrence Network (Spearman, $\it{q}$ < 0.05, $|\rho|$ ≥ 0.30)", 200),
        ("C", fig.add_subplot(gs_right[1, 0]), "UC", uc_cand, net_json["UC"], r"UC Co-Occurrence Network (Spearman, $\it{q}$ < 0.05, $|\rho|$ ≥ 0.30)", 160),
    ]
    cls_col_net = {
        "Shared_Depleted": "#2b7bba", "Shared_Enriched": "#7c3aed",
        "Direct_CD_Higher": "#c44536", "Direct_UC_Higher": "#e68a2e",
        "CD_vs_HC_only": "#fca5a5", "UC_vs_HC_only": "#fcd34d",
        "Opposite_Direction_not_CD_UC_LEfSe": "#93c5fd",
        "Non_Significant": "#94a3b8",
    }

    net_axes = []
    for _, ax_n, grp_name, cand_sp, n_meta, title, max_draw_edges in net_specs:
        net_axes.append(ax_n)
        corr_mat, p_mat = stats.spearmanr(X_prev.loc[y == grp_name, cand_sp].values, axis=0)
        iu = np.triu_indices(len(cand_sp), k=1)
        q_vals = multipletests(p_mat[iu], method="fdr_bh")[1]
        rhos = corr_mat[iu]

        G_full = nx.Graph()
        G_full.add_nodes_from(cand_sp)
        edges_list = []
        for k_i, (i, j) in enumerate(zip(*iu)):
            if q_vals[k_i] < 0.05 and abs(rhos[k_i]) >= 0.30:
                G_full.add_edge(cand_sp[i], cand_sp[j], weight=float(abs(rhos[k_i])), sign=1 if rhos[k_i] > 0 else -1)
                edges_list.append((cand_sp[i], cand_sp[j], float(rhos[k_i])))

        deg_full = dict(G_full.degree())
        betw_full = nx.betweenness_centrality(G_full)
        edges_sorted = sorted(edges_list, key=lambda x: -abs(x[2]))[:max_draw_edges]
        connected = [n for n, d in deg_full.items() if d > 0]
        G_vis = nx.Graph()
        G_vis.add_nodes_from(connected)
        for u, v, r in edges_sorted:
            G_vis.add_edge(u, v, weight=abs(r), rho=r)

        pos_raw = nx.spring_layout(G_full.subgraph(connected), k=1.35, iterations=220, seed=42)
        arr_xy = np.array([pos_raw[n] for n in connected])
        dxy = arr_xy - arr_xy.mean(axis=0)
        rr, th = np.hypot(dxy[:, 0], dxy[:, 1]), np.arctan2(dxy[:, 1], dxy[:, 0])
        r_new = 0.48 * ((rr / max(float(rr.max()), 1e-9)) ** 0.55) + 0.52 * ((stats.rankdata(rr) / max(len(rr), 1)) ** 0.62)
        pos = {n: np.array([r_new[idx] * np.cos(th[idx]), r_new[idx] * np.sin(th[idx])]) for idx, n in enumerate(connected)}

        pos_e = [(u, v) for u, v, d in G_vis.edges(data=True) if d["rho"] > 0]
        neg_e = [(u, v) for u, v, d in G_vis.edges(data=True) if d["rho"] < 0]
        nx.draw_networkx_edges(G_vis, pos, edgelist=pos_e, ax=ax_n, width=0.48, alpha=0.22, edge_color="#64748b")
        nx.draw_networkx_edges(G_vis, pos, edgelist=neg_e, ax=ax_n, width=0.82, alpha=0.62, edge_color="#dc2626", style="dashed")
        nx.draw_networkx_nodes(G_vis, pos, nodelist=connected,
                               node_color=[cls_col_net.get(cls_map.get(n, "Non_Significant"), "#94a3b8") for n in connected],
                               node_size=[20 + deg_full[n] * 1.45 for n in connected],
                               alpha=0.88, linewidths=0.55, edgecolors="white", ax=ax_n)

        ax_n.set_xlim(-1.46, 1.46)
        ax_n.set_ylim(-1.26, 1.06)
        top_hubs = sorted(connected, key=lambda n: -(0.5 * deg_full[n] / max(deg_full.values()) + 0.5 * betw_full[n] / max(max(betw_full.values()), 1e-6)))[:7]
        hubs_by_ang = sorted(top_hubs, key=lambda n: np.arctan2(pos[n][1], pos[n][0]))
        for hn, ang in zip(hubs_by_ang, np.linspace(-np.pi * 0.78, np.pi * 0.85, len(hubs_by_ang))):
            hx, hy = pos[hn]
            ax_n.annotate(fmt_species_label(hn), xy=(hx, hy), xytext=(1.14 * np.cos(ang), 0.88 * np.sin(ang)),
                          fontsize=6.4, ha="left" if np.cos(ang) >= 0 else "right", va="center",
                          bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
                          arrowprops=dict(arrowstyle="-", lw=0.65, color="#475569"))

        ax_n.set_title(title, loc="center", fontsize=9.3, pad=3.5)
        ax_n.axis("off")
        ax_n.text(0.50, 0.015,
                  f"Nodes: {n_meta['n_connected_nodes']} | Total edges: {n_meta['n_edges']} ({n_meta['positive_edges']}+ / {n_meta['negative_edges']}-)\n"
                  f"Density: {fmt2(n_meta['density'])} | Avg clustering: {fmt2(n_meta['avg_clustering'])} (top {len(edges_sorted)} edges drawn)",
                  transform=ax_n.transAxes, fontsize=7.0, ha="center", va="bottom",
                  bbox=dict(boxstyle="round", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    fig.canvas.draw()
    p_lol, p_b, p_c = ax_lol.get_position(), net_axes[0].get_position(), net_axes[1].get_position()
    fig.text(max(p_lol.x0 - 0.045, 0.01), p_lol.y1 + 0.024, "A", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig.text(p_b.x0 - 0.008, p_b.y1 + 0.022, "B", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig.text(p_b.x0 - 0.008, p_c.y1 + 0.022, "C", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")

    net_handles = [
        patches.Patch(color="#2b7bba", label="Shared depleted"),
        patches.Patch(color="#7c3aed", label="Shared enriched"),
        patches.Patch(color="#c44536", label="CD-distinct (CD > UC)"),
        patches.Patch(color="#e68a2e", label="UC-distinct (UC > CD)"),
        patches.Patch(color="#fca5a5", label="CD vs. HC only"),
        patches.Patch(color="#fcd34d", label="UC vs. HC only"),
        patches.Patch(color="#93c5fd", label="Divergent vs. HC"),
    ]
    fig.legend(handles=net_handles, loc="lower center", bbox_to_anchor=(0.755, 0.006), ncol=4, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", fontsize=7.0, columnspacing=0.9, handlelength=1.1)

    save_fig(fig, FIG_MAIN_DIR / "Figure 4.png", FIG_MAIN_DIR / "Figure 4.tif")
    print(f"Saved {FIG_MAIN_DIR / 'Figure 4.png'} and .tif")


if __name__ == "__main__":
    main()
