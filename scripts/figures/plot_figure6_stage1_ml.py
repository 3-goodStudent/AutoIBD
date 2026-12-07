"""Generate Figure 6 (Stage 1 IBD vs. HC: 14-Model ROC, Confusion Matrices, TreeSHAP & Cross-Cohort LOCO)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import (
    FIG_MAIN_DIR,
    RES_DIR,
    draw_roc_cm_top_row,
    fmt2,
    load_species_and_meta,
    plot_paired_shap_panel,
    reconstruct_stage_models,
    save_fig,
)


def main() -> None:
    meta, X_all, _ = load_species_and_meta()
    y1_te, t2, probs_s1, shap1_mat, shap1_feats, X_te1_df = reconstruct_stage_models(meta, X_all, stage=1)
    loco_df = pd.read_csv(RES_DIR / "loco_validation.csv")
    shap1 = pd.read_csv(RES_DIR / "shap_top20_stage1.csv")

    best1_nm = str(t2.iloc[-1]["Model"])
    r1_best = t2.iloc[-1]
    cm1_ho = np.array([[int(r1_best["TN"]), int(r1_best["FP"])], [int(r1_best["FN"]), int(r1_best["TP"])]])
    l1 = loco_df[(loco_df["Task"] == "Stage1_IBD_vs_HC") & (loco_df["Model"] == best1_nm) & (loco_df["Features"] == "RawRelAbund")].set_index("Cohort")
    m1_ex = l1.loc["PRJNA400072"]
    cm1_ex = np.array([[int(m1_ex["TN"]), int(m1_ex["FP"])], [int(m1_ex["FN"]), int(m1_ex["TP"])]])

    W_FIG, H_FIG, S_SQ = 11.6, 8.2, 2.60
    w_sq = S_SQ / W_FIG
    x_C = 7.590 / W_FIG
    y_bot_in, h_bot_in = 0.680, 3.360
    y_bot, h_bot = y_bot_in / H_FIG, h_bot_in / H_FIG
    x_lbl_AD, x_lbl_CE = 0.255 / W_FIG, 7.130 / W_FIG
    y_lbl_bot = (y_bot_in + h_bot_in + 0.19) / H_FIG

    fig6 = plt.figure(figsize=(W_FIG, H_FIG))
    draw_roc_cm_top_row(
        fig6, y1_te, t2, probs_s1, best1_nm,
        f"Stage 1 (IBD vs. HC) ROC (n = {len(y1_te)})",
        f"Holdout Test ({best1_nm}, n = {len(y1_te)})", "Blues",
        f"LOCO PRJNA400072 ({best1_nm}, n = {int(m1_ex['N'])})", "Greens",
        cm1_ex, cm1_ho,
    )

    x_bar6, w_bar6 = 1.897, 1.940
    x_bee6 = x_bar6 + w_bar6 + 0.110
    x_cax6, w_cax6 = 6.323, 0.120
    w_bee6 = (x_cax6 - 0.100) - x_bee6
    plot_paired_shap_panel(
        fig6,
        fig6.add_axes([x_bar6 / W_FIG, y_bot, w_bar6 / W_FIG, h_bot]),
        fig6.add_axes([x_bee6 / W_FIG, y_bot, w_bee6 / W_FIG, h_bot]),
        fig6.add_axes([x_cax6 / W_FIG, y_bot, w_cax6 / W_FIG, h_bot]),
        shap1[shap1["Model"] == best1_nm],
        shap1_mat, shap1_feats, X_te1_df,
        title_str="", bee_xlabel="SHAP value (impact → IBD)",
    )
    fig6.text(x_lbl_AD, y_lbl_bot, "D", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig6.text(0.5 * (x_bar6 + x_bee6 + w_bee6) / W_FIG, (y_bot_in + h_bot_in + 0.055) / H_FIG,
              f"Stage 1 TreeSHAP Top 20 Microbial Drivers ({best1_nm})", fontsize=9.4, fontweight="bold", ha="center", va="bottom", color="#0f172a")

    ax_lo1 = fig6.add_axes([x_C, y_bot, w_sq, h_bot])
    cohorts1 = ["PRJEB15371", "PRJNA400072"]
    c_lbls = ["PRJEB15371\n(China, n=86)", "PRJNA400072\n(USA/NL, n=211)"]
    x_c = np.array([0.0, 0.72])
    raw_auc = [l1.loc[c, "AUC"] for c in cohorts1]
    raw_lo = [l1.loc[c, "AUC"] - l1.loc[c, "AUC_CI_low"] for c in cohorts1]
    raw_hi_err = [l1.loc[c, "AUC_CI_high"] - l1.loc[c, "AUC"] for c in cohorts1]
    raw_hi = [l1.loc[c, "AUC_CI_high"] for c in cohorts1]
    ax_lo1.set_axisbelow(True)
    ax_lo1.grid(axis="y", ls=":", lw=0.55, color="#cbd5e1", zorder=0)
    ax_lo1.bar(x_c, raw_auc, width=0.40, yerr=[raw_lo, raw_hi_err], capsize=3.5,
               color="#2b7bba", edgecolor="#1e293b", linewidth=0.8, alpha=0.90,
               error_kw=dict(ecolor="#0f172a", lw=1.15, capthick=1.15), zorder=3)
    for xi, r_v, r_h in zip(x_c, raw_auc, raw_hi):
        ax_lo1.text(xi, r_h + 0.012, fmt2(r_v), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f172a")
    ax_lo1.axhline(0.50, ls="--", lw=0.9, color="#64748b", zorder=2)
    ax_lo1.set_xticks(x_c)
    ax_lo1.set_xticklabels(c_lbls, fontsize=7.0, rotation=14, ha="right")
    ax_lo1.set_xlim(-0.40, 1.12)
    ax_lo1.set_ylim(0.40, 1.08)
    ax_lo1.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_lo1.set_ylabel("LOCO ROC AUC (95% CI)", fontsize=8.4, labelpad=4.5)
    ax_lo1.set_title("Stage 1 Cross-Cohort LOCO Validation", loc="center", fontsize=9.4, pad=4)
    fig6.text(x_lbl_CE, y_lbl_bot, "E", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")

    save_fig(fig6, FIG_MAIN_DIR / "Figure 6.png", FIG_MAIN_DIR / "Figure 6.tif")
    print(f"Saved {FIG_MAIN_DIR / 'Figure 6.png'} and .tif")


if __name__ == "__main__":
    main()
