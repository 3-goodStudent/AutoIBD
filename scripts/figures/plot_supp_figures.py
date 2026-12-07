"""Generate Supplementary Figures S1–S5 into `figures/supplementary/`.

  - S1: PCA before ComBat batch correction
  - S2: PCA after ComBat batch correction
  - S3: Geographic downsampling, age/sex OOF stratification & per-cohort HC FPR audit
  - S4: Stage 1 Top 20 TreeSHAP feature dependence grid
  - S5: Stage 2 Top 20 TreeSHAP feature dependence grid

Usage:
  python scripts/figures/plot_supp_figures.py              # Generate all S1–S5
  python scripts/figures/plot_supp_figures.py --only S4 S5 # Generate selected figures only
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from _common import (
    COHORT_PALETTE,
    FIG_SUPP_DIR,
    RES_DIR,
    add_panel_label,
    fmt2,
    load_script_module,
    load_species_and_meta,
    make_shap_dependence_grid,
    reconstruct_stage_models,
    save_fig,
)


def plot_s1_s2(meta: pd.DataFrame, X_prev: pd.DataFrame, targets: set[str]) -> None:
    s2_mod = load_script_module("autoibd_s2", "02_statistical_and_network_analysis.py")
    X_cb = s2_mod.combat_parametric(X_prev.T, meta["BioProjectID"].values, np.zeros(len(meta))).T
    markers = {"HC": "o", "UC": "^", "CD": "s"}

    for key, fname, mat_df, title_tag in [
        ("S1", "Supplementary Figure S1.png", X_prev, "Before ComBat Correction"),
        ("S2", "Supplementary Figure S2.png", X_cb, "After ComBat Correction"),
    ]:
        if key not in targets:
            continue
        coords = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(mat_df.values))
        var = PCA(n_components=2, random_state=42).fit(StandardScaler().fit_transform(mat_df.values)).explained_variance_ratio_ * 100.0
        fig, ax = plt.subplots(figsize=(8.6, 6.4))
        for bp in sorted(meta["BioProjectID"].unique()):
            for hd in ["HC", "UC", "CD"]:
                m = ((meta["BioProjectID"] == bp) & (meta["Host_disease"] == hd)).values
                if m.any():
                    ax.scatter(coords[m, 0], coords[m, 1], s=24, alpha=0.68, color=COHORT_PALETTE[bp], marker=markers[hd])
        h_bp = [patches.Patch(color=COHORT_PALETTE[b], label=b) for b in ["PRJNA429990", "PRJEB15371", "PRJNA400072", "PRJNA398089", "PRJEB1220", "PRJNA389280"]]
        h_hd = [plt.Line2D([0], [0], marker=markers[h], color="w", markerfacecolor="#334155", markersize=7, label=h) for h in ["HC", "UC", "CD"]]
        leg1 = ax.legend(handles=h_bp, title="Batch (Cohort)", loc="upper right", frameon=True, fontsize=8.0, labelspacing=0.25, borderpad=0.30)
        ax.add_artist(leg1)
        ax.legend(handles=h_hd, title="Disease", loc="lower right", frameon=True, fontsize=8.0, labelspacing=0.25, borderpad=0.30)
        ax.set_xlabel(f"PC1 ({var[0]:.2f}% variance)")
        ax.set_ylabel(f"PC2 ({var[1]:.2f}% variance)")
        ax.set_title(title_tag, loc="center", pad=4)
        save_fig(fig, FIG_SUPP_DIR / fname)
        print(f"Saved {FIG_SUPP_DIR / fname}")


def plot_s3(meta: pd.DataFrame) -> None:
    with open(RES_DIR / "sensitivity_analyses.json") as f:
        sens = json.load(f)

    fig3, axes3 = plt.subplots(1, 3, figsize=(12.8, 4.4))
    fig3.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.18, wspace=0.26)

    ax = axes3[0]
    full_s1, full_s2 = float(sens["full_cohort_oof"]["stage1_oof_auc"]), float(sens["full_cohort_oof"]["stage2_oof_auc"])
    n_ibd_tot = int(meta["Host_disease"].isin(["CD", "UC"]).sum())
    cats = [
        f"Full Cohort\n(n={len(meta):,}/{n_ibd_tot})",
        f"West vs. Asia\n(n={sens['western_vs_asian_10seeds']['balanced_total_n']})",
        f"USA vs. non-US\n(n={sens['usa_vs_non_usa_10seeds']['balanced_total_n']})",
    ]
    s1_vals = [full_s1, sens["western_vs_asian_10seeds"]["stage1_auc_mean_sd"][0], sens["usa_vs_non_usa_10seeds"]["stage1_auc_mean_sd"][0]]
    s1_sds = [0.0, sens["western_vs_asian_10seeds"]["stage1_auc_mean_sd"][1], sens["usa_vs_non_usa_10seeds"]["stage1_auc_mean_sd"][1]]
    s2_vals = [full_s2, sens["western_vs_asian_10seeds"]["stage2_auc_mean_sd"][0], sens["usa_vs_non_usa_10seeds"]["stage2_auc_mean_sd"][0]]
    s2_sds = [0.0, sens["western_vs_asian_10seeds"]["stage2_auc_mean_sd"][1], sens["usa_vs_non_usa_10seeds"]["stage2_auc_mean_sd"][1]]
    xk = np.arange(len(cats))
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls=":", lw=0.5, color="#cbd5e1", zorder=0)
    ax.bar(xk - 0.18, s1_vals, width=0.35, yerr=s1_sds, capsize=2.5, color="#2b7bba", edgecolor="#1e293b", lw=0.6, label="Stage 1 (IBD vs. HC)", zorder=3)
    ax.bar(xk + 0.18, s2_vals, width=0.35, yerr=s2_sds, capsize=2.5, color="#e68a2e", edgecolor="#1e293b", lw=0.6, label="Stage 2 (CD vs. UC)", zorder=3)
    for xi, v1, sd1, v2, sd2 in zip(xk, s1_vals, s1_sds, s2_vals, s2_sds):
        ax.text(xi - 0.18, v1 + sd1 + 0.012, fmt2(v1), ha="center", va="bottom", fontsize=7.6)
        ax.text(xi + 0.18, v2 + sd2 + 0.012, fmt2(v2), ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xk)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0.50, 1.12)
    ax.set_ylabel("10-Fold OOF AUC (HistGBM)")
    ax.set_title("Geographic Downsampling Sensitivity", loc="center", fontsize=9.4, pad=4)
    add_panel_label(ax, "A", x=-0.12, y=1.06, fontsize=13.0)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.4)

    ax = axes3[1]
    st_keys = ["Sex_Male", "Sex_Female", "Age_<18", "Age_18_40", "Age_>40"]
    st_lbls = ["Male", "Female", "Age <18", "18–40", "Age >40"]
    s1_st = [sens["oof_stratification"]["Stage1"][k]["auc"] for k in st_keys]
    s2_st = [sens["oof_stratification"]["Stage2"][k]["auc"] for k in st_keys]
    xs = np.arange(len(st_keys))
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls=":", lw=0.5, color="#cbd5e1", zorder=0)
    ax.bar(xs - 0.18, s1_st, width=0.35, color="#2b7bba", edgecolor="#1e293b", lw=0.6, label="Stage 1 OOF AUC", zorder=3)
    ax.bar(xs + 0.18, s2_st, width=0.35, color="#c44536", edgecolor="#1e293b", lw=0.6, label="Stage 2 OOF AUC", zorder=3)
    for xi, v1, v2 in zip(xs, s1_st, s2_st):
        ax.text(xi - 0.18, v1 + 0.012, fmt2(v1), ha="center", va="bottom", fontsize=7.4)
        ax.text(xi + 0.18, v2 + 0.012, fmt2(v2), ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(st_lbls, fontsize=7.8)
    ax.set_ylim(0.50, 1.12)
    ax.set_ylabel("10-Fold OOF ROC AUC (HistGBM)")
    ax.set_title("Age & Sex Stratified OOF Performance", loc="center", fontsize=9.4, pad=4)
    add_panel_label(ax, "B", x=-0.12, y=1.06, fontsize=13.0)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.5)

    ax = axes3[2]
    bps = ["PRJEB15371", "PRJNA400072", "PRJEB1220", "PRJNA429990", "PRJNA398089", "PRJNA389280"]
    c1_auc = [sens["oof_stratification"]["Stage1"][f"Cohort_{b}"]["auc"] for b in bps]
    c1_fpr = [sens["oof_stratification"]["Stage1"][f"Cohort_{b}"]["hc_fpr"] for b in bps]
    xc = np.arange(len(bps))
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls=":", lw=0.5, color="#cbd5e1", zorder=0)
    ax.bar(xc - 0.20, c1_auc, width=0.32, color="#1b9e77", edgecolor="#1e293b", lw=0.6, label="Stage 1 OOF AUC", zorder=3)
    ax.bar(xc + 0.20, c1_fpr, width=0.32, color="#dc2626", edgecolor="#1e293b", lw=0.6, alpha=0.82, label="HC False-Positive Rate", zorder=3)
    for xi, va, vf in zip(xc, c1_auc, c1_fpr):
        ax.text(xi - 0.20, va + 0.015, f"{va:.2f}", ha="center", va="bottom", fontsize=6.9)
        ax.text(xi + 0.21, vf + 0.015, f"{vf*100:.0f}%", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xc)
    ax.set_xticklabels(bps, rotation=22, ha="right", fontsize=7.4)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Proportion / AUC")
    ax.set_title("Per-Cohort OOF AUC vs. Control FPR", loc="center", fontsize=9.4, pad=4)
    add_panel_label(ax, "C", x=-0.12, y=1.06, fontsize=13.0)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.4)

    save_fig(fig3, FIG_SUPP_DIR / "Supplementary Figure S3.png")
    print(f"Saved {FIG_SUPP_DIR / 'Supplementary Figure S3.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AutoIBD Supplementary Figures S1–S5.")
    parser.add_argument("--only", nargs="+", choices=["S1", "S2", "S3", "S4", "S5"], default=["S1", "S2", "S3", "S4", "S5"])
    args = parser.parse_args()
    targets = set(args.only)

    meta, X_all, _ = load_species_and_meta()
    if targets & {"S1", "S2"}:
        plot_s1_s2(meta, X_all, targets)
    if "S3" in targets:
        plot_s3(meta)
    if "S4" in targets:
        _, t2, _, shap1_mat, shap1_feats, X_te1_df = reconstruct_stage_models(meta, X_all, stage=1)
        best1_nm = str(t2.iloc[-1]["Model"])
        shap1 = pd.read_csv(RES_DIR / "shap_top20_stage1.csv")
        make_shap_dependence_grid(
            shap1[shap1["Model"] == best1_nm], shap1_mat, shap1_feats, X_te1_df,
            f"Stage 1 (IBD vs. HC) Top 20 TreeSHAP Feature Dependence Plots ({best1_nm}, Holdout Test n = {len(X_te1_df)})",
            FIG_SUPP_DIR / "Supplementary Figure S4.png",
        )
        print(f"Saved {FIG_SUPP_DIR / 'Supplementary Figure S4.png'}")
    if "S5" in targets:
        _, t3, _, shap2_mat, shap2_feats, X_te2_df = reconstruct_stage_models(meta, X_all, stage=2)
        best2_nm = str(t3.iloc[-1]["Model"])
        shap2 = pd.read_csv(RES_DIR / "shap_top20_stage2.csv")
        make_shap_dependence_grid(
            shap2[shap2["Model"] == best2_nm], shap2_mat, shap2_feats, X_te2_df,
            f"Stage 2 (CD vs. UC) Top 20 TreeSHAP Feature Dependence Plots ({best2_nm}, Holdout IBD Test n = {len(X_te2_df)})",
            FIG_SUPP_DIR / "Supplementary Figure S5.png",
        )
        print(f"Saved {FIG_SUPP_DIR / 'Supplementary Figure S5.png'}")


if __name__ == "__main__":
    main()
