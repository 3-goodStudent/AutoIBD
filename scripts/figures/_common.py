"""Shared utilities, styling, data loaders, and ML/SHAP helpers for AutoIBD figure scripts."""

import ast
from decimal import Decimal, ROUND_HALF_UP
import importlib.util
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "datasets"
RES_DIR = REPO_ROOT / "results"
SCRIPTS_DIR = REPO_ROOT / "scripts"
FIG_MAIN_DIR = REPO_ROOT / "figures" / "main"
FIG_SUPP_DIR = REPO_ROOT / "figures" / "supplementary"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

GRP_PALETTE = {"HC": "#2b7bba", "UC": "#e68a2e", "CD": "#c44536"}
COHORT_PALETTE = {
    "PRJNA429990": "#e41a1c",
    "PRJEB15371": "#377eb8",
    "PRJNA400072": "#4daf4a",
    "PRJNA398089": "#984ea3",
    "PRJEB1220": "#ff7f00",
    "PRJNA389280": "#a65628",
}
DISP_MODEL = {"RandomForest": "Random Forest", "ExtraTrees": "Extra Trees"}


def disp_m(m: str) -> str:
    return DISP_MODEL.get(str(m), str(m))


def fmt2(x: float) -> str:
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def fmt3(x: float) -> str:
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def fmt_r2(x: float) -> str:
    val = float(x)
    return "<0.01" if 0.0 < val < 0.005 else fmt2(val)


def fmt_perm_p(p: float) -> str:
    pv = float(p)
    if pv <= 0.001:
        return r"$\it{P}$ < 0.001"
    if pv < 0.01:
        return r"$\it{P}$ < 0.01"
    if pv < 0.05:
        return r"$\it{P}$ < 0.05"
    return rf"$\it{{P}}$ = {fmt2(pv)}"


def fmt_sig_stars(q: float) -> str:
    qv = float(q)
    if qv < 0.001:
        return "***"
    if qv < 0.01:
        return "**"
    if qv < 0.05:
        return "*"
    return "ns"


def add_panel_label(ax, letter: str, x: float = -0.09, y: float = 1.03, fontsize: float = 13.5) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize, fontweight="bold", va="bottom", ha="right", color="#0f172a")


def fmt_species_label(sp_raw: str, tag: str | None = None) -> str:
    """Format microbial taxon in Frontiers italic style (genus/species italic; SGB/sp./strain/clade roman)."""
    sp_str = str(sp_raw).strip()
    if sp_str in ("Other species", "Other_species"):
        base = "Other species"
    elif sp_str.startswith("GGB"):
        base = sp_str
    elif "_sp_" in sp_str:
        genus, strain = sp_str.split("_sp_", 1)
        base = rf"$\it{{{genus}}}$ sp. {strain}"
    else:
        s = sp_str.replace("_", " ")
        toks = s.split()
        if toks[0] == "Candidatus" and len(toks) >= 2:
            base = r"$\it{Candidatus}$ " + " ".join(toks[1:])
        elif len(toks) >= 4 and toks[2] == "clade":
            base = rf"$\it{{{toks[0]}}}$ $\it{{{toks[1]}}}$ " + " ".join(toks[2:])
        elif len(toks) == 2 and toks[1].startswith("SGB"):
            base = rf"$\it{{{toks[0]}}}$ {toks[1]}"
        elif len(toks) == 2:
            base = rf"$\it{{{toks[0]}}}$ $\it{{{toks[1]}}}$"
        else:
            base = rf"$\it{{{toks[0]}}}$ " + " ".join(toks[1:])
    return f"{base} ({tag})" if tag else base


def fmt_species_abbr(sp_raw: str) -> str:
    s = str(sp_raw).strip()
    if s.startswith("GGB"):
        return s.split("_")[0] + "."
    g = s.replace("_", " ").split()[0]
    return rf"$\it{{{g[:6]}}}.$"


def load_script_module(name: str, filename: str):
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_species_and_meta() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load development cohort metadata (n=1,086) and 215-species relative abundance matrix."""
    meta = pd.read_excel(DATA_DIR / "sample_metadata.xlsx", sheet_name="Development_1086")
    meta["SampleID"] = meta["SampleID"].astype(str).str.strip()
    meta = meta.set_index("SampleID")

    sp_xlsx = pd.read_excel(DATA_DIR / "IBD_vs_HC_species_relative_abundance.xlsx")
    full_lineages = [str(s).strip() for s in sp_xlsx.iloc[1:, 0]]
    species_short = [s.split("s__")[-1].strip() for s in full_lineages]
    abund = sp_xlsx.iloc[1:, 1:].copy()
    abund.columns = [str(c).strip() for c in abund.columns]
    abund.index = species_short
    abund = abund.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X_all = abund[meta.index].T
    assert X_all.shape == (1086, 215), f"Expected (1086, 215), got {X_all.shape}"
    return meta, X_all, full_lineages


def load_pathways_and_meta() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 389 prevalent unstratified MetaCyc pathways across 1,085 development samples."""
    meta = pd.read_excel(DATA_DIR / "sample_metadata.xlsx", sheet_name="Development_1086")
    meta["SampleID"] = meta["SampleID"].astype(str).str.strip()
    meta = meta.set_index("SampleID")

    pw_xlsx = pd.read_excel(DATA_DIR / "MetaCyc_pathway_relative_abundance.xlsx")
    pw_names = [str(s).strip() for s in pw_xlsx.iloc[1:, 0]]
    pw_mat = pw_xlsx.iloc[1:, 1:].copy()
    pw_mat.columns = [str(c).strip() for c in pw_mat.columns]
    pw_mat.index = pw_names
    avail_ids = [sid for sid in meta.index if sid in set(pw_mat.columns)]
    X_pw = pw_mat[avail_ids].apply(pd.to_numeric, errors="coerce").fillna(0.0).T
    return meta.loc[avail_ids], X_pw


def save_fig(fig: plt.Figure, out_png: Path | str, out_tif: Path | str | None = None, crop_pad_px: int | None = None) -> None:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.15 if crop_pad_px is None else 0.05, facecolor="white")
    if crop_pad_px is not None:
        img_rgb = Image.open(out_png).convert("RGB")
        arr = np.asarray(img_rgb)
        mask = np.any(arr < 248, axis=2)
        ys_nz, xs_nz = np.where(mask)
        if len(ys_nz) and len(xs_nz):
            cropped = img_rgb.crop((int(xs_nz.min()), int(ys_nz.min()), int(xs_nz.max()) + 1, int(ys_nz.max()) + 1))
            canvas = Image.new("RGB", (cropped.width + 2 * crop_pad_px, cropped.height + 2 * crop_pad_px), (255, 255, 255))
            canvas.paste(cropped, (crop_pad_px, crop_pad_px))
            canvas.save(out_png, dpi=(300, 300))
    if out_tif is not None:
        out_tif = Path(out_tif)
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        Image.open(out_png).convert("RGB").save(out_tif, compression="tiff_lzw", dpi=(300, 300))
    plt.close(fig)


def add_confidence_ellipse(ax, x, y, color, n_std=1.5, lw=1.5, ls="-"):
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-12))
    ax.add_patch(Ellipse(xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta, edgecolor=color, facecolor=color, alpha=0.10, lw=lw, ls=ls))
    ax.add_patch(Ellipse(xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta, edgecolor=color, facecolor="none", lw=lw, ls=ls))


def reconstruct_stage_models(meta: pd.DataFrame, X_all: pd.DataFrame, stage: int):
    """Fit exact Best_Params pipelines for Stage 1 or Stage 2, verifying AUC and computing TreeSHAP."""
    import shap

    s3_mod = load_script_module("autoibd_s3", "03_train_and_validate_models.py")
    y_3class = meta["Host_disease"]
    train_idx, test_idx = train_test_split(meta.index, test_size=0.20, stratify=y_3class, random_state=42)

    if stage == 1:
        y_all = (y_3class != "HC").astype(int)
        tr_ids, te_ids = train_idx, test_idx
        t_df = pd.read_csv(RES_DIR / "table2_stage1_14models.csv")
    else:
        tr_ids = [i for i in train_idx if y_3class.loc[i] in ("CD", "UC")]
        te_ids = [i for i in test_idx if y_3class.loc[i] in ("CD", "UC")]
        y_all = (y_3class.loc[tr_ids + te_ids] == "CD").astype(int)
        t_df = pd.read_csv(RES_DIR / "table3_stage2_14models.csv")

    ratio = float((y_all.loc[tr_ids] == 0).sum() / (y_all.loc[tr_ids] == 1).sum())
    cfg = s3_mod.get_14_models(ratio)
    best_nm = str(t_df.iloc[-1]["Model"])
    probs = {}
    shap_mat, shap_feats = None, None
    for _, row in t_df.iterrows():
        mname = str(row["Model"])
        pipe = cfg[mname]["pipe"]
        pipe.set_params(**ast.literal_eval(str(row["Best_Params"])))
        pipe.fit(X_all.loc[tr_ids], y_all.loc[tr_ids])
        yp = pipe.predict_proba(X_all.loc[te_ids])[:, 1]
        assert abs(roc_auc_score(y_all.loc[te_ids], yp) - float(row["AUC"])) < 1e-6
        probs[mname] = yp
        if mname == best_nm:
            X_te_kept = pipe.named_steps["prev"].transform(X_all.loc[te_ids])
            shap_feats = list(pipe.named_steps["prev"].feature_names_out_)
            sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(X_te_kept)
            if isinstance(sv, list):
                sv = sv[1]
            elif getattr(sv, "ndim", 2) == 3:
                sv = sv[:, :, 1]
            shap_mat = sv

    return y_all.loc[te_ids].values, t_df, probs, shap_mat, shap_feats, X_all.loc[te_ids]


def plot_cm_heatmap(ax, cm: np.ndarray, labels: list[str], title: str, panel_letter: str = "", cmap_name: str = "Blues") -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = cm / np.maximum(row_sums, 1) * 100.0
    ax.imshow(pct, cmap=cmap_name, vmin=0, vmax=100, aspect="auto")
    ax.axhline(0.5, color="white", lw=1.8, zorder=3)
    ax.axvline(0.5, color="white", lw=1.8, zorder=3)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#cbd5e1")
        sp.set_linewidth(0.8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            col_txt = "white" if pct[i, j] > 55 else "#0f172a"
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center", color=col_txt, fontsize=8.8, fontweight="bold", zorder=4)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.set_xlabel("Predicted Label", fontsize=8.4, labelpad=3)
    ax.set_ylabel("True Label", fontsize=8.4, labelpad=3)
    ax.set_title(title, loc="center", fontsize=9.2, pad=4)
    if panel_letter:
        add_panel_label(ax, panel_letter, x=-0.10, y=1.06, fontsize=13.5)


def _beeswarm_offsets(sv: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_pts = len(sv)
    if n_pts == 0:
        return np.zeros(0)
    span = float(np.ptp(sv))
    if span < 1e-12:
        return rng.uniform(-0.26, 0.26, size=n_pts)
    bins = np.linspace(float(sv.min()) - 1e-9, float(sv.max()) + 1e-9, 36)
    bin_idx = np.digitize(sv, bins) - 1
    counts = np.bincount(np.clip(bin_idx, 0, len(bins) - 2), minlength=len(bins) - 1)
    max_c = max(int(counts.max()), 1)
    offs = np.zeros(n_pts)
    for i, b in enumerate(bin_idx):
        b = int(np.clip(b, 0, len(counts) - 1))
        amp = 0.03 + 0.27 * (counts[b] / max_c) ** 0.75
        offs[i] = rng.uniform(-amp, amp)
    return offs


def plot_paired_shap_panel(
    fig: plt.Figure,
    ax_bar,
    ax_bee,
    cax,
    sh_best: pd.DataFrame,
    shap_mat: np.ndarray,
    shap_feats: list[str],
    X_eval_df: pd.DataFrame,
    title_str: str,
    bee_xlabel: str,
    panel_letter: str = "",
) -> None:
    sh_plot = sh_best.iloc[::-1].reset_index(drop=True)
    y_s = np.arange(len(sh_plot))
    bar_cols = plt.cm.viridis(np.linspace(0.95, 0.06, len(sh_plot)))

    ax_bar.set_axisbelow(True)
    ax_bar.grid(axis="x", ls=":", lw=0.55, color="#cbd5e1", zorder=0)
    vals = sh_plot["mean_abs_SHAP"].values
    max_v = float(vals.max())
    ax_bar.barh(y_s, vals, color=bar_cols, height=0.72, alpha=0.93, zorder=3)

    star_dx = max_v * 0.036
    for yi, (_, row) in enumerate(sh_plot.iterrows()):
        bcls = str(row["Biomarker_Class"])
        if bcls in ("Direct_CD_Higher", "Direct_UC_Higher"):
            ax_bar.scatter(row["mean_abs_SHAP"] + star_dx, yi, marker="*", s=54, color="#dc2626", edgecolors="none", zorder=5)
        elif bcls in ("Shared_Depleted", "Shared_Enriched"):
            ax_bar.scatter(row["mean_abs_SHAP"] + star_dx, yi, marker="*", s=54, color="#1d4ed8", edgecolors="none", zorder=5)

    ax_bar.set_yticks(y_s)
    ax_bar.set_yticklabels([fmt_species_label(sp) for sp in sh_plot["species"]], fontsize=7.0)
    ax_bar.set_ylim(-0.65, len(sh_plot) - 0.35)
    ax_bar.set_xlim(0.0, max_v * 1.16)
    ax_bar.set_xlabel("Mean |SHAP value|", fontsize=8.3)
    if title_str:
        ax_bar.set_title(title_str, loc="left", fontsize=9.6, pad=6)
    if panel_letter:
        add_panel_label(ax_bar, panel_letter, x=-0.10, y=1.025, fontsize=13.5)

    star_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#dc2626", markersize=8.2, label="Subtype-distinct species"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#1d4ed8", markersize=8.2, label="Shared species"),
    ]
    ax_bar.legend(handles=star_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", fontsize=6.6, handletextpad=0.35)

    feat_idx_map = {fn: idx for idx, fn in enumerate(shap_feats)}
    ax_bee.axvline(0.0, color="#64748b", lw=0.85, zorder=2)
    for yi, (_, row) in enumerate(sh_plot.iterrows()):
        sp = row["species"]
        fi = feat_idx_map[sp]
        sv = shap_mat[:, fi].astype(float)
        fv = X_eval_df[sp].values.astype(float)
        fmin = float(fv.min())
        hi_p = float(np.percentile(fv, 95)) if np.max(fv) > fmin else fmin + 1.0
        norm_fv = np.clip((fv - fmin) / max(hi_p - fmin, 1e-9), 0.0, 1.0)
        order = np.argsort(norm_fv)
        yj = yi + _beeswarm_offsets(sv, seed=42 + yi)
        ax_bee.axhline(yi, ls=":", lw=0.45, color="#e2e8f0", zorder=1)
        ax_bee.scatter(sv[order], yj[order], c=norm_fv[order], cmap="viridis", vmin=0.0, vmax=1.0, s=10.5, alpha=0.85, edgecolors="none", zorder=4)

    ax_bee.set_yticks(y_s)
    ax_bee.set_yticklabels([])
    ax_bee.tick_params(axis="y", length=0)
    ax_bee.spines["left"].set_visible(False)
    ax_bee.set_ylim(-0.65, len(sh_plot) - 0.35)
    ax_bee.tick_params(axis="x", labelsize=8.0)
    ax_bee.set_xlabel(bee_xlabel, fontsize=8.3)

    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0.0, 1.0))
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=7.3)
    cbar.set_label("Feature value", fontsize=8.0, labelpad=-6)


def draw_roc_cm_top_row(fig, y_true, t_tbl, probs_dict, best_nm, stage_title, ho_title, ho_cmap, ex_title, ex_cmap, ex_cm, ho_cm) -> None:
    """Shared pixel-aligned top row (Panels A, B, C) for Figures 6 and 7."""
    W_FIG, H_FIG, S_SQ = 11.6, 8.2, 2.60
    w_sq, h_sq = S_SQ / W_FIG, S_SQ / H_FIG
    x_A, x_B, x_C = 0.690 / W_FIG, 4.140 / W_FIG, 7.590 / W_FIG
    y_top = 5.080 / H_FIG
    x_lbl_AD, x_lbl_B, x_lbl_CE = 0.255 / W_FIG, 3.680 / W_FIG, 7.130 / W_FIG
    y_lbl_top = (5.080 + S_SQ + 0.19) / H_FIG
    cmap14 = plt.cm.tab20(np.linspace(0, 1, 14))

    ax_roc = fig.add_axes([x_A, y_top, w_sq, h_sq])
    ax_roc.set_axisbelow(True)
    ax_roc.grid(True, ls=":", lw=0.5, color="#e2e8f0", zorder=0)
    t_desc = t_tbl.sort_values("AUC", ascending=False).reset_index(drop=True)
    for idx_r, row in t_desc.iterrows():
        m = row["Model"]
        fpr, tpr, _ = roc_curve(y_true, probs_dict[m])
        is_best = m == best_nm
        is_sec = m == "CatBoost" and best_nm != "CatBoost"
        lbl = f"{disp_m(m)}: {row['AUC']:.3f} (95% CI: {row['AUC_CI_low']:.3f}–{row['AUC_CI_high']:.3f})"
        ax_roc.plot(fpr, tpr, lw=2.3 if is_best else (1.7 if is_sec else 1.05),
                    alpha=1.0 if (is_best or is_sec) else 0.72,
                    color="#c44536" if is_best else ("#1b9e77" if is_sec else cmap14[idx_r]),
                    label=lbl, zorder=10 if is_best else (8 if is_sec else 2))
    ax_roc.plot([0, 1], [0, 1], "--", lw=0.9, color="#64748b", alpha=0.65)
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("False Positive Rate", fontsize=8.4)
    ax_roc.set_ylabel("True Positive Rate", fontsize=8.4, labelpad=4)
    ax_roc.set_title(stage_title, loc="center", fontsize=9.4, pad=4)
    ax_roc.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=4.65, ncol=1,
                  handlelength=1.05, handletextpad=0.35, labelspacing=0.18, borderpad=0.25)

    lbls = ["HC", "IBD"] if "Stage 1" in stage_title else ["UC", "CD"]
    plot_cm_heatmap(fig.add_axes([x_B, y_top, w_sq, h_sq]), ho_cm, lbls, ho_title, cmap_name=ho_cmap)
    plot_cm_heatmap(fig.add_axes([x_C, y_top, w_sq, h_sq]), ex_cm, lbls, ex_title, cmap_name=ex_cmap)
    fig.text(x_lbl_AD, y_lbl_top, "A", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig.text(x_lbl_B, y_lbl_top, "B", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")
    fig.text(x_lbl_CE, y_lbl_top, "C", fontsize=13.5, fontweight="bold", ha="left", va="bottom", color="#0f172a")


def make_shap_dependence_grid(
    sh_best: pd.DataFrame,
    shap_mat: np.ndarray,
    shap_feats: list[str],
    X_eval_df: pd.DataFrame,
    suptitle_str: str,
    out_png: Path | str,
) -> None:
    """Plot 5x4 grid of Top 20 TreeSHAP feature dependence plots (Relative Abundance vs. SHAP value)."""
    top20 = sh_best.head(20).reset_index(drop=True)
    feat_idx_map = {fn: idx for idx, fn in enumerate(shap_feats)}
    fig, axes = plt.subplots(5, 4, figsize=(13.6, 14.8))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.935, bottom=0.045, hspace=0.44, wspace=0.24)
    fig.suptitle(suptitle_str, fontsize=12.2, fontweight="bold", y=0.972, color="#0f172a")

    for rank_i, (_, row) in enumerate(top20.iterrows()):
        ax = axes.flat[rank_i]
        sp = row["species"]
        bcls = str(row["Biomarker_Class"])
        fi = feat_idx_map[sp]
        x_val = X_eval_df[sp].values.astype(float)
        y_val = shap_mat[:, fi].astype(float)

        if bcls in ("Direct_CD_Higher", "Direct_UC_Higher"):
            pt_col, badge_txt, badge_col = "#dc2626", "Subtype-distinct", "#b91c1c"
        elif bcls in ("Shared_Depleted", "Shared_Enriched"):
            pt_col, badge_txt, badge_col = "#1d4ed8", "Shared", "#1e3a8a"
        else:
            pt_col, badge_txt, badge_col = "#475569", None, None

        ax.axhline(0.0, ls="--", lw=0.75, color="#94a3b8", zorder=1)
        ax.scatter(x_val, y_val, s=16, alpha=0.72, color=pt_col, edgecolors="none", zorder=3)
        ax.set_axisbelow(True)
        ax.grid(True, ls=":", lw=0.45, color="#e2e8f0", zorder=0)
        ax.set_title(f"{rank_i + 1}. " + fmt_species_label(sp), fontsize=8.1, pad=4)
        ax.tick_params(labelsize=7.3)
        if rank_i // 4 == 4:
            ax.set_xlabel("Relative Abundance (%)", fontsize=8.0)
        if rank_i % 4 == 0:
            ax.set_ylabel("SHAP Value", fontsize=8.0)
        if badge_txt:
            ax.text(0.96, 0.93, badge_txt, transform=ax.transAxes, ha="right", va="top",
                    fontsize=6.8, fontweight="bold", color=badge_col,
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cbd5e1", lw=0.7, alpha=0.92),
                    zorder=5)

    save_fig(fig, out_png)
