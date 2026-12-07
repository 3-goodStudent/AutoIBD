"""Generate Figure 7 (Stage 2 CD vs. UC: 14-Model ROC, Confusion Matrices, TreeSHAP & Cross-Cohort LOCO)."""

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
    y2_te, t3, probs_s2, shap2_mat, shap2_feats, X_te2_df = reconstruct_stage_models(meta, X_all, stage=2)
    loco_df = pd.read_csv(RES_DIR / "loco_validation.csv")
    shap2 = pd.read_csv(RES_DIR / "shap_top20_stage2.csv")

    best2_nm = str(t3.iloc[-1]["Model"])
    r2_best = t3.iloc[-1]
    cm2_ho = np.array([[int(r2_best["TN"]), int(r2_best["FP"])], [int(r2_best["FN"]), int(r2_best["TP"])]])
    l2 = loco_df[(loco_df["Task"] == "Stage2_CD_vs_UC") & (loco_df["Model"] == best2_nm) & (loco_df["Features"] == "RawRelAbund")].set_index("Cohort")
    m2_ex = l2.loc["PRJEB1220"]
    cm2_ex = np.array([[int(m2_ex["TN"]), int(m2_ex["FP"])], [int(m2_ex["FN"]), int(m2_ex["TP"])]])

    W_FIG, H_FIG, S_SQ = 11.6, 8.2, 2.60
    w_sq = S_SQ / W_FIG
    x_C = 7.590 / W_FIG
    y_bot_in, h_bot_in = 0.680, 3.360
    y_bot, h_bot = y_bot_in / H_FIG, h_bot_in / H_FIG
    x_lbl_AD, x_lbl_CE = 0.255 / W_FIG, 7.130 / W_FIG
    y_lbl_bot = (y_bot_in + h_bot_in + 0.19) / H_FIG

    fig7 = plt.figure(figsize=(W_FIG, H_FIG))
    draw_roc_cm_top_row(
        fig7, y2_te, t3, probs_s2, best2_nm,
        f"Stage 2 (CD vs. UC) ROC (n = {len(y2_te)} IBD)",
        f"Holdout IBD ({best2_nm}, n = {len(y2_te)})", "Oranges",
        f"LOCO PRJEB1220 IBD ({best2_nm}, n = {int(m2_ex['N'])})", "Purples",
        cm2_ex, cm2_ho,
    )

    x_bar7, w_bar7 = 1.927, 1.940
    x_bee7 = x_bar7 + w_bar7 + 0.110
    x_cax7, w_cax7 = 6.323, 0.120
    w_bee7 = (x_cax7 - 0.100) - x_bee7
    plot_paired_shap_panel(
        fig7,
        fig7.add_axes([x_bar7 / W_FIG, y_bot, w_bar7 / W_FIG, h_bot]),
        fig7.add_axes([x_bee7 / W_FIG, y_bot, w_bee7 / W_FIG, h_bot]),
        fig7.add_axes([x_cax7 / W_FIG, y_bot, w_cax7 / W_FIG, h_bot]),
        shap2[shap2["Model"] == best2_nm],
        shap2_mat, shap2_feats, X_te2_df,
        title_str="", bee_xlabel="SHAP value (impact → CD)",
    )
    fig7.text(x_lbl_AD, y_lbl_bot, "D", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig7.text(0.5 * (x_bar7 + x_bee7 + w_bee7) / W_FIG, (y_bot_in + h_bot_in + 0.055) / H_FIG,
              f"Stage 2 TreeSHAP Top 20 Subtype Drivers ({best2_nm})", fontsize=9.4, fontweight="bold", ha="center", va="bottom", color="#0f172a")

    ax_lo2 = fig7.add_axes([x_C, y_bot, w_sq, h_bot])
    cohorts2 = ["PRJEB1220", "PRJNA400072"]
    c_lbls2 = ["PRJEB1220\n(Europe, n=42)", "PRJNA400072\n(USA/NL, n=156)"]
    x2 = np.array([0.0, 0.72])
    vals = [l2.loc[c, "AUC"] for c in cohorts2]
    lo_err = [l2.loc[c, "AUC"] - l2.loc[c, "AUC_CI_low"] for c in cohorts2]
    hi_err = [l2.loc[c, "AUC_CI_high"] - l2.loc[c, "AUC"] for c in cohorts2]
    his = [l2.loc[c, "AUC_CI_high"] for c in cohorts2]
    ax_lo2.set_axisbelow(True)
    ax_lo2.grid(axis="y", ls=":", lw=0.55, color="#cbd5e1", zorder=0)
    ax_lo2.bar(x2, vals, width=0.40, yerr=[lo_err, hi_err], capsize=3.5,
               color="#c44536", edgecolor="#1e293b", linewidth=0.8, alpha=0.90,
               error_kw=dict(ecolor="#0f172a", lw=1.15, capthick=1.15), zorder=3)
    for xi, v, hi in zip(x2, vals, his):
        ax_lo2.text(xi, hi + 0.012, fmt2(v), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f172a")
    ax_lo2.axhline(0.50, ls="--", lw=0.9, color="#64748b", zorder=2)
    ax_lo2.set_xticks(x2)
    ax_lo2.set_xticklabels(c_lbls2, fontsize=7.0, rotation=14, ha="right")
    ax_lo2.set_xlim(-0.40, 1.12)
    ax_lo2.set_ylim(0.40, 1.08)
    ax_lo2.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_lo2.set_ylabel("LOCO ROC AUC (95% CI)", fontsize=8.4, labelpad=4.5)
    ax_lo2.set_title("Stage 2 Cross-Cohort LOCO Validation", loc="center", fontsize=9.4, pad=4)
    fig7.text(x_lbl_CE, y_lbl_bot, "E", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")

    save_fig(fig7, FIG_MAIN_DIR / "Figure 7.png", FIG_MAIN_DIR / "Figure 7.tif")
    print(f"Saved {FIG_MAIN_DIR / 'Figure 7.png'} and .tif")


if __name__ == "__main__":
    main()
