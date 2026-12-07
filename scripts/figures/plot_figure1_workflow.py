"""Generate Figure 1 (Study Workflow & Multi-Cohort Biomarker/ML Overview, 300 DPI PNG + TIFF)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.patches as patches
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from _common import (
    FIG_MAIN_DIR,
    GRP_PALETTE,
    RES_DIR,
    disp_m,
    fmt2,
    fmt_species_abbr,
    fmt_species_label,
    load_species_and_meta,
    reconstruct_stage_models,
    save_fig,
)


def main() -> None:
    meta, X_all, full_lineages = load_species_and_meta()
    y1_te, t2, probs_s1, shap1_mat, shap1_feats, X_te_df = reconstruct_stage_models(meta, X_all, stage=1)

    fig = plt.figure(figsize=(14.5, 10.2), facecolor="white")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    cw, ch, hh = 0.294, 0.450, 0.048
    xs = [0.018, 0.353, 0.688]
    y_top, y_bot = 0.526, 0.024

    cards = [
        (xs[0], y_top, "Taxonomic Analysis"),
        (xs[1], y_top, "Data Processing"),
        (xs[2], y_top, "Functional Analysis"),
        (xs[0], y_bot, "SHAP Analysis"),
        (xs[1], y_bot, "Machine Learning"),
        (xs[2], y_bot, "Clinical Demonstrator"),
    ]
    for xc, yc, title in cards:
        ax_bg.add_patch(patches.Rectangle((xc, yc), cw, ch - hh, linewidth=1.7, edgecolor="#1ca582", facecolor="white", zorder=1.5))
        ax_bg.add_patch(patches.Rectangle((xc, yc + ch - hh), cw, hh, linewidth=1.5, edgecolor="#111827", facecolor="#dce4e8", zorder=2.0))
        ax_bg.text(xc + cw / 2.0, yc + ch - hh / 2.0, title, ha="center", va="center", fontsize=13.8, fontweight="bold", color="#111827", zorder=2.5)

    def draw_block_arrow(x_s, y_s, x_e, y_e, hw=0.022, hl=0.016, shaft_w=0.010):
        dx, dy = x_e - x_s, y_e - y_s
        L = max(np.hypot(dx, dy), 1e-9)
        ux, uy = dx / L, dy / L
        px, py = -uy, ux
        xb, yb = x_e - ux * hl, y_e - uy * hl
        pts = [
            (x_s + px * shaft_w / 2, y_s + py * shaft_w / 2),
            (xb + px * shaft_w / 2, yb + py * shaft_w / 2),
            (xb + px * hw / 2, yb + py * hw / 2),
            (x_e, y_e),
            (xb - px * hw / 2, yb - py * hw / 2),
            (xb - px * shaft_w / 2, yb - py * shaft_w / 2),
            (x_s - px * shaft_w / 2, y_s - py * shaft_w / 2),
        ]
        ax_bg.add_patch(Polygon(pts, closed=True, facecolor="#dce4e8", edgecolor="#111827", lw=1.2, zorder=3))

    draw_block_arrow(xs[1] - 0.004, y_top + (ch - hh) * 0.50, xs[0] + cw + 0.004, y_top + (ch - hh) * 0.50)
    draw_block_arrow(xs[1] + cw + 0.004, y_top + (ch - hh) * 0.50, xs[2] - 0.004, y_top + (ch - hh) * 0.50)
    draw_block_arrow(0.500, y_top - 0.004, 0.500, y_bot + ch + 0.004)
    draw_block_arrow(xs[1] - 0.004, y_bot + (ch - hh) * 0.50, xs[0] + cw + 0.004, y_bot + (ch - hh) * 0.50)
    draw_block_arrow(xs[1] + cw + 0.004, y_bot + (ch - hh) * 0.50, xs[2] - 0.004, y_bot + (ch - hh) * 0.50)

    def draw_down_chevron(cx, y_hi, y_lo, w=0.052):
        ym = 0.5 * (y_hi + y_lo)
        pts = [(cx - w / 2, y_hi), (cx + w / 2, y_hi), (cx + w / 2, ym + 0.002), (cx, y_lo), (cx - w / 2, ym + 0.002)]
        ax_bg.add_patch(Polygon(pts, closed=True, facecolor="#dce4e8", edgecolor="#111827", lw=1.1, zorder=2.5))

    # Top-Center: Data Processing
    gx, gy = 0.398, 0.884
    colon_pts = [(gx - 0.022, gy - 0.030), (gx - 0.024, gy + 0.017), (gx - 0.017, gy + 0.026),
                 (gx + 0.017, gy + 0.026), (gx + 0.024, gy + 0.017), (gx + 0.022, gy - 0.024),
                 (gx + 0.004, gy - 0.032)]
    cx_c, cy_c = zip(*colon_pts)
    ax_bg.plot(cx_c, cy_c, color="#cf675c", lw=7.0, solid_capstyle="round", solid_joinstyle="round", zorder=2.2)
    ax_bg.plot(cx_c, cy_c, color="#e89b8e", lw=3.5, solid_capstyle="round", solid_joinstyle="round", zorder=2.3)
    t_si = np.linspace(0, 3.0 * np.pi, 80)
    ax_bg.plot(gx + 0.013 * np.sin(t_si * 2.1), gy - 0.002 + 0.014 * np.cos(t_si * 0.65), color="#c95b50", lw=2.0, zorder=2.4)

    ax_bg.add_patch(FancyBboxPatch((0.448, 0.872), 0.186, 0.048, boxstyle="round,pad=0.004,rounding_size=0.012",
                                   facecolor="#e6f4f1", edgecolor="#0f766e", lw=1.3, zorder=2.2))
    ax_bg.text(0.541, 0.905, "ENA / SRA (6 Cohorts)", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f4c5c", zorder=2.5)
    ax_bg.text(0.541, 0.882, "1,086 dev + 124 external", ha="center", va="center", fontsize=8.6, color="#334155", fontweight="bold", zorder=2.5)

    sil_cols = ["#4f8fc0", "#e68a2e", "#cf675c", "#2b9e8f", "#7c6bb1"]
    for row_i, ys_p in enumerate([0.838, 0.803]):
        for col_i in range(9):
            xp = 0.464 + col_i * 0.0190
            col_s = sil_cols[(row_i * 3 + col_i) % len(sil_cols)]
            ax_bg.add_patch(Circle((xp, ys_p + 0.011), 0.0042, facecolor=col_s, edgecolor="none", zorder=2.5))
            ax_bg.add_patch(FancyBboxPatch((xp - 0.0045, ys_p - 0.007), 0.009, 0.013, boxstyle="round,pad=0.001,rounding_size=0.003",
                                           facecolor=col_s, edgecolor="none", zorder=2.5))
    ax_bg.text(0.404, 0.817, "18 HMP2\nvalidation\nsubjects\nheld out", ha="center", va="center",
               fontsize=8.1, color="#475569", linespacing=1.12,
               bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8), zorder=2.5)

    draw_down_chevron(0.500, 0.787, 0.771)

    ax_bg.add_patch(FancyBboxPatch((0.365, 0.705), 0.148, 0.054, boxstyle="round,pad=0.004,rounding_size=0.014",
                                   facecolor="#0f172a", edgecolor="#334155", lw=1.2, zorder=2.2))
    ax_bg.text(0.439, 0.741, "bioBakery v3.1", ha="center", va="center", fontsize=10.6, fontweight="bold", color="white", zorder=2.5)
    ax_bg.text(0.439, 0.718, "MetaPhlAn 4 · HUMAnN 3", ha="center", va="center", fontsize=7.9, color="#5eead4", zorder=2.5)

    tx = np.linspace(0, 2.2 * np.pi, 70)
    for hy, c1, c2 in [(0.748, "#c44536", "#f59e0b"), (0.732, "#2b7bba", "#06b6d4"), (0.716, "#be123c", "#64748b")]:
        hx = 0.525 + np.linspace(0, 0.104, 70)
        y1h, y2h = hy + 0.006 * np.sin(tx), hy - 0.006 * np.sin(tx)
        ax_bg.plot(hx, y1h, color=c1, lw=1.6, zorder=2.5)
        ax_bg.plot(hx, y2h, color=c2, lw=1.6, zorder=2.5)
        for k_r in range(4, len(hx) - 3, 6):
            ax_bg.plot([hx[k_r], hx[k_r]], [y1h[k_r], y2h[k_r]], color="#94a3b8", lw=0.7, zorder=2.3)

    draw_down_chevron(0.500, 0.688, 0.672)

    ax_pie = fig.add_axes([0.365, 0.530, 0.270, 0.140], zorder=3)
    vc = meta["Host_disease"].value_counts()
    n_cd, n_uc, n_hc = int(vc["CD"]), int(vc["UC"]), int(vc["HC"])
    ax_pie.pie(
        [n_uc, n_hc, n_cd],
        labels=[f"UC\nN={n_uc}", f"HC\nN={n_hc}", f"CD\nN={n_cd}"],
        colors=[GRP_PALETTE["UC"], GRP_PALETTE["HC"], GRP_PALETTE["CD"]],
        startangle=140, labeldistance=0.54,
        wedgeprops=dict(edgecolor="white", linewidth=1.2),
        textprops=dict(fontsize=9.4, fontweight="bold", color="white", ha="center", va="center"),
    )
    ax_pie.set_aspect("equal")

    # Top-Left: Taxonomic Analysis
    sp_df = pd.read_csv(RES_DIR / "diff_species_dedup.csv")
    cls_map = sp_df.set_index("species")["Biomarker_Class"].to_dict()
    lin_map = {lin.split("s__")[-1].strip(): lin for lin in full_lineages}
    tax_rows = []
    for sp in sp_df["species"]:
        lin = lin_map.get(sp, "")
        toks = {p.split("__")[0]: p.split("__")[1] for p in lin.split("|") if "__" in p}
        tax_rows.append((toks.get("p", "Unknown"), toks.get("c", "Unknown"), toks.get("o", "Unknown"),
                         toks.get("f", "Unknown"), toks.get("g", "Unknown"), sp))
    _p_rank = {"Firmicutes": 0, "Actinobacteria": 1, "Bacteroidetes": 2, "Proteobacteria": 4}
    tax_df = pd.DataFrame(tax_rows, columns=["p", "c", "o", "f", "g", "s"])
    tax_df["_p_ord"] = tax_df["p"].map(lambda x: _p_rank.get(x, 3))
    tax_df = tax_df.sort_values(["_p_ord", "p", "c", "o", "f", "g", "s"]).drop(columns=["_p_ord"]).reset_index(drop=True)
    tax_df["theta"] = np.linspace(0.08, 2 * np.pi - 0.08, len(tax_df), endpoint=False)

    ax_clad = fig.add_axes([0.028, 0.666, 0.274, 0.256], projection="polar", zorder=3)
    ax_clad.set_facecolor("white")
    for r_ring in [0.18, 0.36, 0.54, 0.70, 0.84]:
        th_c = np.linspace(0, 2 * np.pi, 180)
        ax_clad.plot(th_c, np.full_like(th_c, r_ring), color="#e2e8f0", lw=0.55, ls="--", zorder=1)
    rank_names = ["p", "c", "o", "f", "g", "s"]
    rank_radii = [0.18, 0.36, 0.54, 0.70, 0.84, 0.94]
    segs = [[(0.0, 0.0), (pt, 0.18)] for _, pt in tax_df.groupby("p")["theta"].mean().items()]
    for idx_rk in range(len(rank_names) - 1):
        cols_p, cols_c = rank_names[: idx_rk + 1], rank_names[: idx_rk + 2]
        grp_p = tax_df.groupby(cols_p[0] if len(cols_p) == 1 else cols_p)["theta"].mean()
        grp_c = tax_df.groupby(cols_c)["theta"].mean()
        for key_c, th_c in grp_c.items():
            key_p = key_c[0] if len(cols_c) == 2 else key_c[:-1]
            segs.append([(grp_p.loc[key_p], rank_radii[idx_rk]), (th_c, rank_radii[idx_rk + 1])])
    for (th1, r1), (th2, r2) in segs:
        ax_clad.plot([th1, th2], [r1, r2], color="#334155", lw=0.50, alpha=0.84, zorder=2)

    clad_col_map = {
        "Shared_Depleted": "#2b7bba", "Shared_Enriched": "#7c3aed",
        "Direct_CD_Higher": "#c44536", "Direct_UC_Higher": "#e68a2e",
        "CD_vs_HC_only": "#fca5a5", "UC_vs_HC_only": "#fcd34d",
        "Opposite_Direction_not_CD_UC_LEfSe": "#93c5fd",
        "Non_Significant": "#94a3b8",
    }
    ax_clad.scatter(tax_df["theta"], np.full(len(tax_df), 0.95),
                    c=[clad_col_map.get(cls_map.get(sp, "Non_Significant"), "#94a3b8") for sp in tax_df["s"]],
                    s=15, edgecolors="white", linewidths=0.28, zorder=4)
    for p_nm, _ in tax_df["p"].value_counts().head(4).items():
        th_sub = tax_df.loc[tax_df["p"] == p_nm, "theta"]
        th_min, th_max = float(th_sub.min()), float(th_sub.max())
        th_mid = 0.5 * (th_min + th_max)
        ax_clad.plot(np.linspace(th_min, th_max, 40), np.full(40, 1.00), color="#64748b", lw=1.2, alpha=0.65, zorder=3)
        deg_raw = np.degrees(th_mid) % 360.0
        rot_tan = (deg_raw - 90.0) if (0.0 <= deg_raw <= 180.0) else (deg_raw + 90.0)
        ax_clad.text(th_mid, 1.085, p_nm, fontsize=7.2, ha="center", va="center", rotation=rot_tan, rotation_mode="anchor", color="#1e293b", fontweight="bold")
    ax_clad.set_ylim(0, 1.20)
    ax_clad.set_xticks([])
    ax_clad.set_yticks([])
    ax_clad.spines["polar"].set_visible(False)

    draw_down_chevron(0.165, 0.664, 0.646)

    ax_venn = fig.add_axes([0.022, 0.528, 0.286, 0.116], zorder=3)
    ax_venn.set_xlim(0.0, 11.48)
    ax_venn.set_ylim(0.0, 3.30)
    ax_venn.set_aspect("equal")
    ax_venn.axis("off")

    cd_sig_m = (sp_df["CD_HC_fdr"] < 0.05) & (sp_df["CD_HC_LDA"] > 2.0)
    uc_sig_m = (sp_df["UC_HC_fdr"] < 0.05) & (sp_df["UC_HC_LDA"] > 2.0)
    n_sh_dep = int((sp_df["Biomarker_Class"] == "Shared_Depleted").sum())
    n_sh_enr = int((sp_df["Biomarker_Class"] == "Shared_Enriched").sum())
    n_cd_dep_only = int((cd_sig_m & (sp_df["CD_HC_Enriched"] == "HC")).sum()) - n_sh_dep
    n_uc_dep_only = int((uc_sig_m & (sp_df["UC_HC_Enriched"] == "HC")).sum()) - n_sh_dep
    n_cd_enr_only = int((cd_sig_m & (sp_df["CD_HC_Enriched"] == "CD")).sum()) - n_sh_enr
    n_uc_enr_only = int((uc_sig_m & (sp_df["UC_HC_Enriched"] == "UC")).sum()) - n_sh_enr
    n_dir_uc = int((sp_df["Biomarker_Class"] == "Direct_UC_Higher").sum())
    n_dir_cd = int((sp_df["Biomarker_Class"] == "Direct_CD_Higher").sum())

    y_tag_align, y_hdr_align = 2.66, 3.12

    def _draw_dir_venn(cx1, cx2, cy, r1, r2, c1_col, c1_edge, c2_col, c2_edge, ov_col, left_v, mid_v, right_v, tag1, tag2, hdr_txt):
        ax_venn.add_patch(Circle((cx1, cy), r1, facecolor=c1_col, edgecolor="none", alpha=0.55, zorder=2))
        ax_venn.add_patch(Circle((cx2, cy), r2, facecolor=c2_col, edgecolor="none", alpha=0.55, zorder=2))
        clip_c = Circle((cx1, cy), r1, facecolor="none", edgecolor="none", zorder=0)
        ov_p = Circle((cx2, cy), r2, facecolor=ov_col, edgecolor="none", alpha=0.86, zorder=3)
        ax_venn.add_patch(clip_c)
        ax_venn.add_patch(ov_p)
        ov_p.set_clip_path(clip_c)
        ax_venn.add_patch(Circle((cx1, cy), r1, facecolor="none", edgecolor=c1_edge, lw=1.0, zorder=4))
        ax_venn.add_patch(Circle((cx2, cy), r2, facecolor="none", edgecolor=c2_edge, lw=1.0, zorder=4))
        x_mid = 0.5 * ((cx2 - r2) + (cx1 + r1))
        x_left = 0.5 * ((cx1 - r1) + (cx2 - r2))
        x_right = 0.5 * ((cx1 + r1) + (cx2 + r2))
        ax_venn.text(x_left, cy, str(left_v), ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a", zorder=5)
        ax_venn.text(x_mid, cy, str(mid_v), ha="center", va="center", fontsize=10.0, fontweight="bold", color="white", zorder=5)
        ax_venn.text(x_right, cy, str(right_v), ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0f172a", zorder=5)
        ax_venn.text(x_left, y_tag_align, tag1, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#334155")
        ax_venn.text(x_right, y_tag_align, tag2, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#334155")
        ax_venn.text(0.5 * ((cx1 - r1) + (cx2 + r2)), y_hdr_align, hdr_txt, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1e293b")

    _draw_dir_venn(1.56, 2.52, 1.66, 0.84, 0.78, "#93c5fd", "#1d4ed8", "#fde68a", "#b45309", "#2b7bba", n_cd_dep_only, n_sh_dep, n_uc_dep_only, "CD↓", "UC↓", "Depleted vs. HC")
    _draw_dir_venn(5.12, 6.06, 1.66, 0.76, 0.66, "#fca5a5", "#b91c1c", "#fcd34d", "#b45309", "#7c3aed", n_cd_enr_only, n_sh_enr, n_uc_enr_only, "CD↑", "UC↑", "Enriched vs. HC")
    ax_venn.plot([7.32, 7.32], [0.85, 3.15], ls="--", lw=0.85, color="#cbd5e1", zorder=1)
    ax_venn.add_patch(Circle((8.54, 1.66), 0.76, facecolor="#e68a2e", edgecolor="#b45309", alpha=0.86, lw=1.0, zorder=3))
    ax_venn.add_patch(Circle((10.30, 1.66), 0.66, facecolor="#c44536", edgecolor="#991b1b", alpha=0.86, lw=1.0, zorder=3))
    ax_venn.text(8.54, 1.66, str(n_dir_uc), ha="center", va="center", fontsize=10.2, fontweight="bold", color="white", zorder=5)
    ax_venn.text(10.30, 1.66, str(n_dir_cd), ha="center", va="center", fontsize=9.8, fontweight="bold", color="white", zorder=5)
    ax_venn.text(8.54, y_tag_align, "UC > CD", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#9a3412")
    ax_venn.text(10.30, y_tag_align, "CD > UC", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#991b1b")
    ax_venn.text(9.42, y_hdr_align, f"Direct Subtype ({n_dir_uc + n_dir_cd})", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1e293b")
    for lx, ly, lcol, ltxt in [
        (0.55, 0.54, "#2b7bba", f"Shared depleted ({n_sh_dep})"),
        (6.05, 0.54, "#7c3aed", f"Shared enriched ({n_sh_enr})"),
        (0.55, 0.18, "#e68a2e", f"Direct UC > CD ({n_dir_uc})"),
        (6.05, 0.18, "#c44536", f"Direct CD > UC ({n_dir_cd})"),
    ]:
        ax_venn.add_patch(Circle((lx, ly), 0.15, facecolor=lcol, edgecolor="none"))
        ax_venn.text(lx + 0.28, ly, ltxt, ha="left", va="center", fontsize=7.3, color="#1f2937")

    # Top-Right: Functional Analysis
    pw_df = pd.read_csv(RES_DIR / "diff_pathways_dedup.csv")
    sig_pw = pw_df[(pw_df["CD_UC_fdr"] < 0.05) & (pw_df["CD_UC_LDA"] > 2.0)]
    top_cd_pw = sig_pw[sig_pw["CD_UC_Enriched"] == "CD"].nlargest(10, "CD_UC_LDA").iloc[::-1].reset_index(drop=True)
    top_uc_pw = sig_pw[sig_pw["CD_UC_Enriched"] == "UC"].nlargest(10, "CD_UC_LDA").iloc[::-1].reset_index(drop=True)

    def fmt_pw_short(s: str) -> str:
        s = str(s).split(": ")[-1] if ": " in str(s) else str(s)
        s = s.replace("superpathway of ", "superpathway: ")
        if len(s) > 33:
            cut = s[:31].rfind(" ")
            s = s[: (cut if cut > 17 else 31)] + "..."
        return s

    for ax_pos, sub_df, bar_col, strip_txt, show_x in [
        ([0.697, 0.753, 0.251, 0.163], top_cd_pw, "#e08256", "CD-Enriched Pathways (Top 10)", False),
        ([0.697, 0.576, 0.251, 0.163], top_uc_pw, "#7f97c9", "UC-Enriched Pathways (Top 10)", True),
    ]:
        ax_pw = fig.add_axes(ax_pos, zorder=3)
        yp = np.arange(len(sub_df))
        ax_pw.barh(yp, sub_df["CD_UC_LDA"].values, color=bar_col, height=0.74, edgecolor="none")
        for yi, nm in zip(yp, sub_df["pathway"]):
            ax_pw.text(0.08, yi, fmt_pw_short(nm), va="center", ha="left", fontsize=6.7, color="#0f172a")
        ax_pw.set_xlim(0.0, 3.30)
        ax_pw.set_yticks([])
        ax_pw.spines["right"].set_visible(True)
        ax_pw.spines["top"].set_visible(True)
        if not show_x:
            ax_pw.set_xticklabels([])
        else:
            ax_pw.tick_params(axis="x", labelsize=7.5, pad=1.8)
            ax_pw.set_xlabel("LDA Score", fontsize=8.0, labelpad=1.8)
        strip_x = ax_pos[0] + ax_pos[2]
        ax_bg.add_patch(patches.Rectangle((strip_x, ax_pos[1]), 0.022, ax_pos[3], facecolor="#d1d5db", edgecolor="#334155", lw=0.8, zorder=3.2))
        ax_bg.text(strip_x + 0.011, ax_pos[1] + ax_pos[3] / 2.0, strip_txt, ha="center", va="center", rotation=270, fontsize=7.4, fontweight="bold", color="#111827", zorder=3.5)

    # Bottom-Left: SHAP Analysis
    best1_nm, best1_auc = str(t2.iloc[-1]["Model"]), float(t2.iloc[-1]["AUC"])
    t3_tmp = pd.read_csv(RES_DIR / "table3_stage2_14models.csv")
    best2_nm, best2_auc = str(t3_tmp.iloc[-1]["Model"]), float(t3_tmp.iloc[-1]["AUC"])
    ax_bg.text(0.165, 0.411, f"TreeSHAP Interpretability (Stage 1 {best1_nm}, Top 15)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f172a", zorder=2.5)
    sh1_csv = pd.read_csv(RES_DIR / "shap_top20_stage1.csv").head(15)
    top15_sp = sh1_csv["species"].tolist()[::-1]
    feat_idx_map = {fn: i for i, fn in enumerate(shap1_feats)}
    y_sh = np.arange(len(top15_sp))

    ax_sh_bar = fig.add_axes([0.122, 0.072, 0.058, 0.318], zorder=3)
    mean_sh_vals = [float(sh1_csv.loc[sh1_csv["species"] == sp, "mean_abs_SHAP"].iloc[0]) for sp in top15_sp]
    max_sh15 = max(mean_sh_vals)
    ax_sh_bar.barh(y_sh, mean_sh_vals, color=plt.cm.viridis(np.linspace(0.92, 0.08, len(top15_sp))), height=0.72)
    for row_k, (sp, val) in enumerate(zip(top15_sp, mean_sh_vals)):
        bcls = str(sh1_csv.loc[sh1_csv["species"] == sp, "Biomarker_Class"].iloc[0])
        if bcls in ("Direct_CD_Higher", "Direct_UC_Higher"):
            ax_sh_bar.scatter(val + max_sh15 * 0.06, row_k, marker="*", s=38, color="#dc2626", zorder=5)
        elif bcls in ("Shared_Depleted", "Shared_Enriched"):
            ax_sh_bar.scatter(val + max_sh15 * 0.06, row_k, marker="*", s=38, color="#1d4ed8", zorder=5)
    ax_sh_bar.set_yticks(y_sh)
    ax_sh_bar.set_yticklabels([fmt_species_label(sp) for sp in top15_sp], fontsize=6.65)
    ax_sh_bar.set_xlim(0.0, max_sh15 * 1.22)
    ax_sh_bar.tick_params(axis="x", labelsize=7.0, pad=1.8)
    ax_sh_bar.set_xlabel("Mean |SHAP value|", fontsize=7.1, labelpad=1.8)
    ax_sh_bar.grid(axis="x", alpha=0.25, lw=0.5)

    ax_sh_bee = fig.add_axes([0.191, 0.072, 0.058, 0.318], zorder=3)
    rng_bee = np.random.default_rng(42)
    ax_sh_bee.axvline(0.0, color="#475569", lw=0.8, zorder=1)
    for row_k, sp in enumerate(top15_sp):
        sv = shap1_mat[:, feat_idx_map[sp]]
        fv = X_te_df[sp].values.astype(float)
        hi_p = np.percentile(fv, 95) if np.max(fv) > 0 else 1.0
        norm_fv = np.clip(fv / max(hi_p, 1e-6), 0.0, 1.0)
        ax_sh_bee.scatter(sv, row_k + rng_bee.uniform(-0.22, 0.22, size=len(sv)), c=norm_fv, cmap="viridis", vmin=0.0, vmax=1.0, s=5.0, alpha=0.80, edgecolors="none", zorder=3)
    ax_sh_bee.set_yticks(y_sh)
    ax_sh_bee.set_yticklabels([])
    ax_sh_bee.tick_params(axis="x", labelsize=7.0, pad=1.8)
    ax_sh_bee.set_xlabel("SHAP value (>0: IBD)", fontsize=7.1, labelpad=1.8)

    cax = fig.add_axes([0.256, 0.118, 0.007, 0.216], zorder=3)
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1)), cax=cax)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=6.8, pad=1.5)
    cbar.set_label("Feature value", fontsize=6.9, labelpad=-6)

    # Bottom-Center: Machine Learning
    ax_bg.add_patch(FancyBboxPatch((0.368, 0.366), 0.125, 0.046, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#fff7ed", edgecolor="#ea580c", lw=1.3, zorder=2.2))
    ax_bg.text(0.4305, 0.395, "scikit-learn", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#0369a1", zorder=2.5)
    ax_bg.text(0.4305, 0.374, "14 ML Algorithms", ha="center", va="center", fontsize=7.6, color="#9a3412", zorder=2.5)
    ax_bg.add_patch(FancyBboxPatch((0.507, 0.366), 0.125, 0.046, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#eff6ff", edgecolor="#1d4ed8", lw=1.3, zorder=2.2))
    ax_bg.text(0.5695, 0.395, "Python", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1e3a8a", zorder=2.5)
    ax_bg.text(0.5695, 0.374, "10-Fold CV + External", ha="center", va="center", fontsize=7.3, color="#ca8a04", fontweight="bold", zorder=2.5)
    draw_down_chevron(0.500, 0.358, 0.342)

    ax_ml_roc = fig.add_axes([0.391, 0.165, 0.222, 0.158], zorder=3)
    cmap14 = plt.cm.tab20(np.linspace(0, 1, 14))
    for ir, row in t2.sort_values("AUC", ascending=False).reset_index(drop=True).iterrows():
        m = row["Model"]
        fpr, tpr, _ = roc_curve(y1_te, probs_s1[m])
        is_best = m == best1_nm
        ax_ml_roc.plot(fpr, tpr, lw=2.0 if is_best else 0.85, alpha=1.0 if is_best else 0.68,
                       color="#c44536" if is_best else cmap14[ir],
                       label=f"{disp_m(m)}: {row['AUC']:.3f} ({row['AUC_CI_low']:.3f}–{row['AUC_CI_high']:.3f})" if ir < 4 else None,
                       zorder=8 if is_best else 2)
    ax_ml_roc.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.45)
    ax_ml_roc.set_xlabel("False Positive Rate", fontsize=7.6, labelpad=1.5)
    ax_ml_roc.set_ylabel("True Positive Rate", fontsize=7.6, labelpad=1.5)
    ax_ml_roc.set_title("Stage 1 Held-Out Test ROC (14 Models)", fontsize=8.3, fontweight="bold", pad=3.5, loc="center")
    ax_ml_roc.tick_params(labelsize=7.0)
    ax_ml_roc.legend(loc="lower right", fontsize=6.0, handlelength=1.1, labelspacing=0.22, borderpad=0.28, frameon=True, framealpha=0.92)
    draw_down_chevron(0.500, 0.115, 0.100)

    ax_bg.add_patch(FancyBboxPatch((0.366, 0.036), 0.132, 0.056, boxstyle="round,pad=0.003,rounding_size=0.008", facecolor="#f6c945", edgecolor="#111827", lw=1.2, zorder=2.2))
    ax_bg.text(0.432, 0.077, "Select Best Models", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111827", zorder=2.5)
    ax_bg.text(0.432, 0.052, f"S1: {best1_nm} (AUC {fmt2(best1_auc)})\nS2: {best2_nm} (AUC {fmt2(best2_auc)})", ha="center", va="center", fontsize=7.3, color="#1f2937", linespacing=1.18, zorder=2.5)
    ax_bg.annotate("", xy=(0.526, 0.064), xytext=(0.500, 0.064), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#111827"), zorder=3)

    ax_auc_sch = fig.add_axes([0.533, 0.044, 0.098, 0.050], zorder=3)
    xr = np.linspace(0, 1, 50)
    yr = np.clip(xr ** 0.28, 0, 1)
    ax_auc_sch.fill_between(xr, 0, yr, color="#bbf7d0", alpha=0.85)
    ax_auc_sch.plot(xr, yr, color="#15803d", lw=1.6)
    ax_auc_sch.plot([0, 1], [0, 1], color="#64748b", ls="--", lw=0.8)
    ax_auc_sch.text(0.55, 0.34, "AUC", fontsize=8.3, fontweight="bold", color="#14532d", ha="center")
    ax_auc_sch.text(0.42, 0.88, "ROC", fontsize=7.4, fontweight="bold", color="#15803d", ha="center")
    ax_auc_sch.set_xticks([])
    ax_auc_sch.set_yticks([])
    ax_auc_sch.set_xlabel("FPR", fontsize=7.0, labelpad=1.2)
    ax_auc_sch.set_ylabel("TPR", fontsize=7.0, labelpad=1.2)

    # Bottom-Right: Clinical Demonstrator
    ax_bg.add_patch(patches.Rectangle((0.700, 0.278), 0.270, 0.134, facecolor="#f8fafc", edgecolor="#64748b", lw=1.0, zorder=2.1))
    ax_bg.add_patch(patches.Rectangle((0.700, 0.384), 0.270, 0.028, facecolor="#e2e8f0", edgecolor="#64748b", lw=0.8, zorder=2.2))
    ax_bg.text(0.835, 0.398, "IBD Diagnostic & Subtyping System (AutoIBD)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a", zorder=2.5)
    ax_bg.text(0.835, 0.368, f"Two-Stage Diagnostic Model: Stage 1 {best1_nm} · Stage 2 {best2_nm}", ha="center", va="center", fontsize=6.9, color="#475569", zorder=2.5)
    for xb, fc, ec, t1, t2_txt, tc1, tc2 in [
        (0.708, "#dbeafe", "#2563eb", "Stage 1", f"IBD vs. HC\n{fmt2(best1_auc)} AUC", "#1d4ed8", "#1e3a8a"),
        (0.7965, "#fef3c7", "#d97706", "Stage 2", f"CD vs. UC\n{fmt2(best2_auc)} AUC", "#b45309", "#78350f"),
        (0.885, "#dcfce7", "#16a34a", "External", "Cross-Cohort\nLOCO & HMP2", "#15803d", "#14532d"),
    ]:
        ax_bg.add_patch(FancyBboxPatch((xb, 0.288), 0.077, 0.066, boxstyle="round,pad=0.002,rounding_size=0.008", facecolor=fc, edgecolor=ec, lw=0.9, zorder=2.3))
        ax_bg.text(xb + 0.0385, 0.332, t1, fontsize=7.5, fontweight="bold", color=tc1, ha="center", va="center", zorder=2.5)
        ax_bg.text(xb + 0.0385, 0.306, t2_txt, fontsize=6.3, color=tc2, ha="center", va="center", zorder=2.5)

    ax_bg.add_patch(FancyBboxPatch((0.710, 0.215), 0.120, 0.044, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#fff1f2", edgecolor="#e11d48", lw=1.2, zorder=2.2))
    ax_bg.text(0.770, 0.237, "Streamlit App", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#be123c", zorder=2.5)
    ax_bg.add_patch(FancyBboxPatch((0.840, 0.215), 0.120, 0.044, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#eff6ff", edgecolor="#1d4ed8", lw=1.2, zorder=2.2))
    ax_bg.text(0.900, 0.237, "Two-Stage ML", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1e3a8a", zorder=2.5)

    ax_bg.add_patch(patches.Rectangle((0.700, 0.032), 0.270, 0.166, facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0, zorder=2.1))
    ax_bg.text(0.710, 0.180, "Species Abundance Input", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#0f172a", zorder=2.5)
    ax_bg.text(0.710, 0.153, f"Dev Cohort: {len(meta):,} samples", ha="left", va="center", fontsize=7.3, color="#15803d", fontweight="bold", zorder=2.5)
    ax_bg.text(0.710, 0.129, f"Matched Features: {len(sp_df)} / {len(sp_df)}", ha="left", va="center", fontsize=7.2, color="#334155", zorder=2.5)
    ax_bg.text(0.710, 0.105, "Open Repo: AutoIBD (GitHub)", ha="left", va="center", fontsize=7.2, color="#334155", zorder=2.5)
    ax_bg.add_patch(FancyBboxPatch((0.710, 0.046), 0.114, 0.034, boxstyle="round,pad=0.002,rounding_size=0.006", facecolor="#0f766e", edgecolor="none", zorder=2.4))
    ax_bg.text(0.767, 0.063, "AutoIBD Web Server", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=2.6)

    ax_ui_bar = fig.add_axes([0.856, 0.082, 0.106, 0.096], zorder=3)
    top6 = sh1_csv.head(6).iloc[::-1]
    ax_ui_bar.bar(np.arange(len(top6)), top6["mean_abs_SHAP"].values, color="#2563eb", width=0.64)
    ax_ui_bar.set_xticks(np.arange(len(top6)))
    ax_ui_bar.set_xticklabels([fmt_species_abbr(s) for s in top6["species"]], rotation=35, ha="right", fontsize=6.0)
    ax_ui_bar.tick_params(axis="x", pad=1.0)
    ax_ui_bar.set_yticks([])
    ax_ui_bar.set_title("Top Driver Weights", fontsize=7.2, fontweight="bold", pad=2.5)

    save_fig(fig, FIG_MAIN_DIR / "Figure 1.png", FIG_MAIN_DIR / "Figure 1.tif", crop_pad_px=12)
    print(f"Saved {FIG_MAIN_DIR / 'Figure 1.png'} and .tif")


if __name__ == "__main__":
    main()
