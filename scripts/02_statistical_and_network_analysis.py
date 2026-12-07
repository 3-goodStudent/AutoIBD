"""Step 2: Community Diversity, Ordination/PERMANOVA, Segata LEfSe, and Networks.

Self-contained statistical reanalysis reading strictly from `datasets/`:
  - `datasets/sample_metadata.xlsx` (`Development_1086`, n = 1,086)
  - `datasets/IBD_vs_HC_species_relative_abundance.xlsx` (215 prevalent species)
  - `datasets/MetaCyc_pathway_relative_abundance.xlsx` (389 prevalent unstratified pathways)

Computes and writes to `results/`:
  1. Disease-group Bray-Curtis PERMANOVA (`batch_permanova.csv`)
  2. Alpha diversity Kruskal-Wallis + BH-FDR Mann-Whitney U (`diversity_summary.csv`)
  3. Three-way Segata LEfSe (BH-FDR < 0.05 & LDA > 2.0) on 215 species (`diff_species_dedup.csv`)
     and per-cohort species prevalence (`species_prevalence_by_cohort.csv`)
  4. Three-way Segata LEfSe and Bray-Curtis PERMANOVA on 389 MetaCyc pathways
     (`diff_pathways_dedup.csv`, `pathway_permanova.json`)
  5. CD and UC Spearman co-occurrence networks (`network_metrics.json`)

Requirements:
  - Python packages in `requirements.txt`
  - R with `MASS` installed (`Rscript` available on PATH) for exact Segata LEfSe LDA
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "datasets"
RES_DIR = REPO_ROOT / "results"
RSCRIPT_BIN = shutil.which("Rscript") or "/opt/homebrew/bin/Rscript"


def permanova(dist_mat: np.ndarray, labels: np.ndarray, n_perm: int = 999, seed: int = 42) -> tuple[float, float, float]:
    """Compute one-way PERMANOVA R^2, pseudo-F, and permutation p-value from a symmetric distance matrix."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    D2 = dist_mat ** 2
    row_mean = D2.mean(axis=1, keepdims=True)
    col_mean = D2.mean(axis=0, keepdims=True)
    G = -0.5 * (D2 - row_mean - col_mean + D2.mean())
    ss_tot = float(np.trace(G))

    uniq, inv = np.unique(labels, return_inverse=True)
    k = len(uniq)
    if k < 2 or ss_tot <= 0:
        return 0.0, 0.0, 1.0

    def calc_ss_between(idx: np.ndarray) -> float:
        ss_w = 0.0
        for g in range(k):
            mask = idx == g
            ng = int(mask.sum())
            if ng > 0:
                sub = D2[np.ix_(mask, mask)]
                ss_w += float(sub.sum()) / (2.0 * ng)
        return float(D2.sum()) / (2.0 * n) - ss_w

    ss_tot_fast = float(D2.sum()) / (2.0 * n)
    ss_b = calc_ss_between(inv)
    ss_w = ss_tot_fast - ss_b
    r2 = ss_b / ss_tot_fast
    f_obs = (ss_b / (k - 1)) / (ss_w / (n - k))

    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(inv)
        ss_b_p = calc_ss_between(perm)
        f_p = (ss_b_p / (k - 1)) / ((ss_tot_fast - ss_b_p) / (n - k))
        if f_p >= f_obs:
            ge_count += 1
    pval = (ge_count + 1.0) / (n_perm + 1.0)
    return float(r2), float(f_obs), float(pval)


def combat_parametric(df_features_by_samples: pd.DataFrame, batch: np.ndarray, covar: np.ndarray) -> pd.DataFrame:
    """Parametric empirical-Bayes ComBat (Johnson et al., 2007) preserving biological group covariates."""
    dat = df_features_by_samples.values.astype(float).copy()
    n_genes, n_samples = dat.shape

    batches, batch_idx = np.unique(batch, return_inverse=True)
    n_batch = len(batches)
    batch_design = np.eye(n_batch)[batch_idx]

    cov_levels, cov_idx = np.unique(covar, return_inverse=True)
    cov_design = np.eye(len(cov_levels))[:, 1:][cov_idx] if len(cov_levels) > 1 else np.empty((n_samples, 0))
    design = np.hstack([batch_design, cov_design])

    B_hat = np.linalg.lstsq(design, dat.T, rcond=None)[0]
    n_batches = batch_design.sum(axis=0)
    grand_mean = (n_batches / n_samples) @ B_hat[:n_batch, :]

    fitted_full = design @ B_hat
    resid = dat.T - fitted_full
    var_pooled = np.mean(resid ** 2, axis=0)
    var_pooled = np.where(var_pooled < 1e-12, 1e-12, var_pooled)

    stand_mean = np.repeat(grand_mean[:, None], n_samples, axis=1)
    if cov_design.shape[1] > 0:
        stand_mean += (cov_design @ B_hat[n_batch:, :]).T

    s_data = (dat - stand_mean) / np.sqrt(var_pooled)[:, None]

    gamma_hat = np.linalg.lstsq(batch_design, s_data.T, rcond=None)[0]
    delta_hat = np.zeros((n_batch, n_genes))
    for i in range(n_batch):
        mask = batch_idx == i
        delta_hat[i] = np.var(s_data[:, mask], axis=1, ddof=1)
        delta_hat[i] = np.where(delta_hat[i] < 1e-12, 1e-12, delta_hat[i])

    gamma_bar = gamma_hat.mean(axis=1)
    t2 = np.var(gamma_hat, axis=1, ddof=1)
    t2 = np.where(t2 < 1e-12, 1e-12, t2)

    m = delta_hat.mean(axis=1)
    s2 = np.var(delta_hat, axis=1, ddof=1)
    s2 = np.where(s2 < 1e-12, 1e-12, s2)
    a_prior = (2 * s2 + m ** 2) / s2
    b_prior = (m * s2 + m ** 3) / s2

    gamma_star = np.zeros_like(gamma_hat)
    delta_star = np.zeros_like(delta_hat)
    for i in range(n_batch):
        mask = batch_idx == i
        n_i = int(mask.sum())
        s_sub = s_data[:, mask]
        g_old = gamma_hat[i].copy()
        d_old = delta_hat[i].copy()
        for _ in range(100):
            g_new = (t2[i] * n_i * gamma_hat[i] + d_old * gamma_bar[i]) / (t2[i] * n_i + d_old)
            sum2 = np.sum((s_sub - g_new[:, None]) ** 2, axis=1)
            d_new = (0.5 * sum2 + b_prior[i]) / (n_i / 2.0 + a_prior[i] - 1.0)
            if max(
                np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8)),
                np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8)),
            ) < 1e-4:
                g_old, d_old = g_new, d_new
                break
            g_old, d_old = g_new, d_new
        gamma_star[i] = g_old
        delta_star[i] = np.where(d_old < 1e-12, 1e-12, d_old)

    bayesdata = s_data.copy()
    for i in range(n_batch):
        mask = batch_idx == i
        bayesdata[:, mask] = (s_data[:, mask] - gamma_star[i, :, None]) / np.sqrt(delta_star[i, :, None])

    adj = bayesdata * np.sqrt(var_pooled)[:, None] + stand_mean
    return pd.DataFrame(adj, index=df_features_by_samples.index, columns=df_features_by_samples.columns)


def run_lefse_comparison(
    mat_df: pd.DataFrame,
    g1_ids: list[str],
    g0_ids: list[str],
    g1_name: str,
    g0_name: str,
    prefix: str,
    hierarchical_species: bool = True,
    seed: int = 1982,
) -> pd.DataFrame:
    """Run Segata LEfSe (Kruskal-Wallis + BH-FDR < 0.05 + 30-bootstrap MASS::lda, LDA > 2.0)."""
    if not os.path.exists(RSCRIPT_BIN):
        raise FileNotFoundError(
            "Rscript is required for Segata LEfSe (MASS::lda). Please install R with the MASS package."
        )
    sub_df = mat_df[list(g1_ids) + list(g0_ids)]
    with tempfile.TemporaryDirectory() as td:
        in_csv = os.path.join(td, "mat.csv")
        out_csv = os.path.join(td, "out.csv")
        sub_df.to_csv(in_csv)
        hier_flag = "TRUE" if hierarchical_species else "FALSE"
        r_code = f"""
library(MASS)
set.seed({seed})
mat <- as.matrix(read.csv("{in_csv}", row.names=1, check.names=FALSE))
y <- factor(c(rep("{g1_name}", {len(g1_ids)}), rep("{g0_name}", {len(g0_ids)})))
pvals <- apply(mat, 1, function(v) if(sd(v)==0) 1.0 else kruskal.test(v ~ y)$p.value)
fdr <- rep(1.0, nrow(mat))
names(fdr) <- rownames(mat)
if ({hier_flag}) {{
  is_sp <- grepl(".s__", rownames(mat), fixed=TRUE)
  if (any(is_sp)) fdr[is_sp] <- p.adjust(pvals[is_sp], method="BH")
  if (any(!is_sp)) fdr[!is_sp] <- p.adjust(pvals[!is_sp], method="BH")
}} else {{
  fdr <- p.adjust(pvals, method="BH")
}}

sig <- names(fdr)[fdr < 0.05]
lda_sc <- rep(0.0, nrow(mat))
names(lda_sc) <- rownames(mat)
if (length(sig) >= 2) {{
  X <- t(mat[sig, , drop=FALSE])
  idx1 <- which(y == "{g1_name}")
  idx0 <- which(y == "{g0_name}")
  boots <- matrix(0, nrow=30, ncol=length(sig))
  for (b in 1:30) {{
    b1 <- sample(idx1, floor(length(idx1)*0.66666), replace=FALSE)
    b0 <- sample(idx0, floor(length(idx0)*0.66666), replace=FALSE)
    bi <- c(b1, b0)
    Xb <- X[bi, , drop=FALSE]
    for (j in 1:ncol(Xb)) {{
      Xb[, j] <- Xb[, j] + rnorm(nrow(Xb), 0, pmax(Xb[, j]*0.05, 0.01))
    }}
    yb <- y[bi]
    fit <- suppressWarnings(lda(Xb, grouping=yb, tol=1e-10))
    w <- fit$scaling[, 1]
    w.unit <- w / sqrt(sum(w^2))
    ss <- Xb %*% w
    eff <- abs(mean(ss[yb=="{g1_name}"]) - mean(ss[yb=="{g0_name}"]))
    wfinal <- w.unit * eff
    gm <- abs(colMeans(Xb[yb=="{g1_name}", , drop=FALSE]) - colMeans(Xb[yb=="{g0_name}", , drop=FALSE]))
    boots[b, ] <- (abs(wfinal) + gm) * 0.5
  }}
  lda_sc[sig] <- log10(pmax(1.0, colMeans(boots)))
}}
idx1 <- which(y == "{g1_name}")
idx0 <- which(y == "{g0_name}")
m1 <- rowMeans(mat[, idx1, drop=FALSE])
m0 <- rowMeans(mat[, idx0, drop=FALSE])
enr <- ifelse(m1 >= m0, "{g1_name}", "{g0_name}")
l10avg <- log10(pmax(1.0, pmax(m1, m0)))
out <- data.frame(
  feat=rownames(mat),
  Log10Avg=l10avg,
  Enriched=enr,
  LDA=lda_sc,
  KW_P=pvals,
  BH_FDR=fdr
)
write.csv(out, "{out_csv}", row.names=FALSE)
"""
        subprocess.run([RSCRIPT_BIN, "-e", r_code], check=True)
        res = pd.read_csv(out_csv)

    if hierarchical_species:
        res = res[res["feat"].astype(str).str.contains(".s__", regex=False)].copy()
        res["key"] = res["feat"].astype(str).apply(lambda s: s.split("s__")[-1].strip())
    else:
        res["key"] = res["feat"].astype(str)

    res[f"{prefix}_Log10Avg"] = res["Log10Avg"].astype(float)
    res[f"{prefix}_Enriched"] = res["Enriched"].astype(str)
    res[f"{prefix}_LDA"] = res["LDA"].astype(float)
    res[f"{prefix}_signed_LDA"] = np.where(res["Enriched"] == g1_name, res["LDA"].astype(float), -res["LDA"].astype(float))
    res[f"{prefix}_pval"] = res["KW_P"].astype(float)
    res[f"{prefix}_fdr"] = res["BH_FDR"].astype(float)
    keep = [
        "key",
        f"{prefix}_Log10Avg",
        f"{prefix}_Enriched",
        f"{prefix}_LDA",
        f"{prefix}_signed_LDA",
        f"{prefix}_pval",
        f"{prefix}_fdr",
    ]
    return res[keep].reset_index(drop=True)


def build_network_stats(X_sub: pd.DataFrame, group_name: str, species_subset: list[str], rho_thresh: float = 0.30) -> dict:
    """Spearman co-occurrence network on species relative abundances with BH-FDR < 0.05 and |rho| >= rho_thresh."""
    sub = X_sub[species_subset]
    corr_mat, p_mat = stats.spearmanr(sub.values, axis=0)
    n_sp = len(species_subset)
    iu = np.triu_indices(n_sp, k=1)
    p_vals = p_mat[iu]
    q_vals = multipletests(p_vals, method="fdr_bh")[1]
    rhos = corr_mat[iu]

    G = nx.Graph()
    G.add_nodes_from(species_subset)
    pos_edges = 0
    neg_edges = 0
    for k_idx, (i, j) in enumerate(zip(*iu)):
        if q_vals[k_idx] < 0.05 and abs(rhos[k_idx]) >= rho_thresh:
            G.add_edge(species_subset[i], species_subset[j], weight=float(rhos[k_idx]), q=float(q_vals[k_idx]))
            if rhos[k_idx] > 0:
                pos_edges += 1
            else:
                neg_edges += 1

    deg = dict(G.degree())
    betw = nx.betweenness_centrality(G)
    top_deg = sorted(deg.items(), key=lambda x: -x[1])[:10]
    top_betw = sorted(betw.items(), key=lambda x: -x[1])[:10]
    return {
        "group": group_name,
        "n_samples": int(len(X_sub)),
        "n_candidate_species": int(n_sp),
        "n_connected_nodes": int(sum(1 for _, d in deg.items() if d > 0)),
        "n_edges": int(G.number_of_edges()),
        "positive_edges": int(pos_edges),
        "negative_edges": int(neg_edges),
        "density": float(nx.density(G)),
        "avg_clustering": float(nx.average_clustering(G)),
        "top_degree_hubs": [(sp, int(d)) for sp, d in top_deg],
        "top_betweenness_hubs": [(sp, round(float(b), 4)) for sp, b in top_betw],
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_excel(DATA_DIR / "sample_metadata.xlsx", sheet_name="Development_1086")
    meta["SampleID"] = meta["SampleID"].astype(str).str.strip()
    meta = meta.set_index("SampleID")

    sp_xlsx = pd.read_excel(DATA_DIR / "IBD_vs_HC_species_relative_abundance.xlsx")
    species_full = sp_xlsx.iloc[1:, 0].astype(str).tolist()
    species_short = [s.split("s__")[-1].strip() for s in species_full]
    abund = sp_xlsx.iloc[1:, 1:].copy()
    abund.columns = [str(c).strip() for c in abund.columns]
    abund.index = species_short
    abund = abund.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    X_all = abund[meta.index].T
    y = meta["Host_disease"]
    prev = (X_all > 0).mean(axis=0)
    kept_cols = prev[prev >= 0.10].index.tolist()
    assert len(kept_cols) == 215, f"Expected 215 prevalent species, got {len(kept_cols)}"
    X = X_all[kept_cols].copy()
    print(f"Development cohort: n={len(X)}, prevalent species (>=10%): {len(kept_cols)}")

    # 1. Host Disease Bray-Curtis PERMANOVA
    bc_dist = np.nan_to_num(squareform(pdist(X.values, metric="braycurtis")), nan=0.0)
    r2_dis, f_dis, p_dis = permanova(bc_dist, y.values, n_perm=999, seed=42)
    pd.DataFrame([{"Metric_Factor": "BrayCurtis_Raw_HostDisease", "R2": r2_dis, "Pseudo_F": f_dis, "P_value": p_dis}]).to_csv(
        RES_DIR / "batch_permanova.csv", index=False
    )
    print(f"Species PERMANOVA: R2={r2_dis:.4f}, F={f_dis:.2f}, P={p_dis:.4f}")

    # 2. Alpha Diversity
    rel = X.div(X.sum(axis=1).replace(0, 1.0), axis=0)
    shannon = -np.sum(np.where(rel > 0, rel * np.log(rel.replace(0, 1.0)), 0.0), axis=1)
    simpson = 1.0 - np.sum(rel.values ** 2, axis=1)
    inv_simpson = 1.0 / np.maximum(np.sum(rel.values ** 2, axis=1), 1e-12)
    div_df = pd.DataFrame({"Host_disease": y.values, "Shannon": shannon, "Simpson": simpson, "InvSimpson": inv_simpson}, index=X.index)

    div_rows = []
    for metric in ["Shannon", "Simpson", "InvSimpson"]:
        _, kw_p = stats.kruskal(
            div_df.loc[div_df["Host_disease"] == "HC", metric],
            div_df.loc[div_df["Host_disease"] == "CD", metric],
            div_df.loc[div_df["Host_disease"] == "UC", metric],
        )
        p_pairs = []
        for a, b in [("CD", "HC"), ("UC", "HC"), ("CD", "UC")]:
            _, p_ab = stats.mannwhitneyu(
                div_df.loc[div_df["Host_disease"] == a, metric],
                div_df.loc[div_df["Host_disease"] == b, metric],
                alternative="two-sided",
            )
            p_pairs.append(p_ab)
        q_pairs = multipletests(p_pairs, method="fdr_bh")[1]
        div_rows.append(
            {
                "Metric": metric,
                "HC_median_IQR": f"{div_df.loc[y=='HC', metric].median():.3f} ({div_df.loc[y=='HC', metric].quantile(0.25):.3f}-{div_df.loc[y=='HC', metric].quantile(0.75):.3f})",
                "CD_median_IQR": f"{div_df.loc[y=='CD', metric].median():.3f} ({div_df.loc[y=='CD', metric].quantile(0.25):.3f}-{div_df.loc[y=='CD', metric].quantile(0.75):.3f})",
                "UC_median_IQR": f"{div_df.loc[y=='UC', metric].median():.3f} ({div_df.loc[y=='UC', metric].quantile(0.25):.3f}-{div_df.loc[y=='UC', metric].quantile(0.75):.3f})",
                "KW_P": kw_p,
                "CD_vs_HC_q": q_pairs[0],
                "UC_vs_HC_q": q_pairs[1],
                "CD_vs_UC_q": q_pairs[2],
            }
        )
    pd.DataFrame(div_rows).to_csv(RES_DIR / "diversity_summary.csv", index=False)

    # PCoA variance explained & NMDS stress
    D2 = bc_dist ** 2
    G = -0.5 * (D2 - D2.mean(axis=1, keepdims=True) - D2.mean(axis=0, keepdims=True) + D2.mean())
    eigvals = np.linalg.eigvalsh(G)[::-1]
    pos_eig = eigvals[eigvals > 0]
    pcoa_var = pos_eig[:2] / pos_eig.sum() * 100.0

    W = np.sqrt(X.values)
    W = W / np.maximum(W.max(axis=0, keepdims=True), 1e-12)
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    bc_w = np.nan_to_num(squareform(pdist(W, metric="braycurtis")), nan=0.0)
    D2_w = bc_w ** 2
    G_w = -0.5 * (D2_w - D2_w.mean(axis=1, keepdims=True) - D2_w.mean(axis=0, keepdims=True) + D2_w.mean())
    ev_w, evec_w = np.linalg.eigh(G_w)
    init_pcoa = evec_w[:, ::-1][:, :2] * np.sqrt(np.maximum(ev_w[::-1][:2], 1e-12))
    mds = MDS(n_components=2, metric=False, dissimilarity="precomputed", n_init=1, max_iter=500, eps=1e-6, normalized_stress=True, random_state=42)
    mds.fit(bc_w, init=init_pcoa)
    nmds_stress = float(mds.stress_)
    print(f"Species PCoA: PC1={pcoa_var[0]:.2f}%, PC2={pcoa_var[1]:.2f}% | NMDS stress={nmds_stress:.4f}")

    # 3. Three-Way Segata LEfSe Species Analysis
    lin_map_dot = dict(zip(species_short, [s.replace("|", ".") for s in species_full]))
    X_dev_215 = abund.loc[kept_cols, meta.index].copy()
    X_dev_1m = X_dev_215.div(X_dev_215.sum(axis=0).replace(0, 1.0), axis=1) * 1e6
    clade_dict = {}
    for sp_short, row in X_dev_1m.iterrows():
        parts = lin_map_dot[sp_short].split(".")
        for k in range(1, len(parts) + 1):
            cl = ".".join(parts[:k])
            clade_dict[cl] = clade_dict.get(cl, 0.0) + row.values
    clade_df = pd.DataFrame(clade_dict, index=X_dev_1m.columns).T

    cd_ids = meta.index[y == "CD"].tolist()
    uc_ids = meta.index[y == "UC"].tolist()
    hc_ids = meta.index[y == "HC"].tolist()

    d_cd_hc = run_lefse_comparison(clade_df, cd_ids, hc_ids, "CD", "HC", "CD_HC", hierarchical_species=True).rename(columns={"key": "species"})
    d_uc_hc = run_lefse_comparison(clade_df, uc_ids, hc_ids, "UC", "HC", "UC_HC", hierarchical_species=True).rename(columns={"key": "species"})
    d_cd_uc = run_lefse_comparison(clade_df, cd_ids, uc_ids, "CD", "UC", "CD_UC", hierarchical_species=True).rename(columns={"key": "species"})
    diff_sp = d_cd_hc.merge(d_uc_hc, on="species").merge(d_cd_uc, on="species")
    order_map = {sp: idx for idx, sp in enumerate(kept_cols)}
    diff_sp["_ord"] = diff_sp["species"].map(order_map)
    diff_sp = diff_sp.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    def classify_row(r):
        sig_cd = (r["CD_HC_fdr"] < 0.05) and (r["CD_HC_LDA"] > 2.0)
        sig_uc = (r["UC_HC_fdr"] < 0.05) and (r["UC_HC_LDA"] > 2.0)
        sig_direct = (r["CD_UC_fdr"] < 0.05) and (r["CD_UC_LDA"] > 2.0)
        if sig_cd and sig_uc and r["CD_HC_Enriched"] == "CD" and r["UC_HC_Enriched"] == "UC":
            return "Shared_Enriched"
        if sig_cd and sig_uc and r["CD_HC_Enriched"] == "HC" and r["UC_HC_Enriched"] == "HC":
            return "Shared_Depleted"
        if sig_direct:
            return "Direct_CD_Higher" if r["CD_UC_Enriched"] == "CD" else "Direct_UC_Higher"
        if sig_cd and sig_uc:
            return "Opposite_Direction_not_CD_UC_LEfSe"
        if sig_cd and not sig_uc:
            return "CD_vs_HC_only"
        if sig_uc and not sig_cd:
            return "UC_vs_HC_only"
        return "Non_Significant"

    diff_sp["Biomarker_Class"] = diff_sp.apply(classify_row, axis=1)
    diff_sp["Shared_IBD_Direction"] = np.where(
        diff_sp["Biomarker_Class"] == "Shared_Enriched", "↑ (Enriched in IBD)",
        np.where(diff_sp["Biomarker_Class"] == "Shared_Depleted", "↓ (Depleted in IBD)", ""),
    )
    sig_du_mask = (diff_sp["CD_UC_fdr"] < 0.05) & (diff_sp["CD_UC_LDA"] > 2.0)
    diff_sp["Direct_CD_vs_UC_Sig"] = sig_du_mask
    diff_sp["Direct_CD_vs_UC_Dir"] = np.where(sig_du_mask, np.where(diff_sp["CD_UC_Enriched"] == "CD", "CD>UC", "UC>CD"), "")
    diff_sp.to_csv(RES_DIR / "diff_species_dedup.csv", index=False)

    cd_sig_m = (diff_sp["CD_HC_fdr"] < 0.05) & (diff_sp["CD_HC_LDA"] > 2.0)
    uc_sig_m = (diff_sp["UC_HC_fdr"] < 0.05) & (diff_sp["UC_HC_LDA"] > 2.0)
    print(f"Species LEfSe: CD vs HC={int(cd_sig_m.sum())}, UC vs HC={int(uc_sig_m.sum())}, Direct CD vs UC={int(sig_du_mask.sum())}")
    print("Biomarker classes:", diff_sp["Biomarker_Class"].value_counts().to_dict())

    # Per-cohort prevalence
    prev_rows = []
    for sp in kept_cols:
        rec = {
            "species": sp,
            "Biomarker_Class": diff_sp.loc[diff_sp["species"] == sp, "Biomarker_Class"].values[0],
            "Overall_HC_prev": float((X.loc[y == "HC", sp] > 0).mean()),
            "Overall_CD_prev": float((X.loc[y == "CD", sp] > 0).mean()),
            "Overall_UC_prev": float((X.loc[y == "UC", sp] > 0).mean()),
        }
        for bp in ["PRJNA429990", "PRJEB15371", "PRJNA400072", "PRJNA398089", "PRJEB1220", "PRJNA389280"]:
            for grp in ["HC", "CD", "UC"]:
                mask = (meta["BioProjectID"] == bp) & (y == grp)
                rec[f"{bp}_{grp}_prev"] = float((X.loc[mask, sp] > 0).mean()) if mask.sum() > 0 else np.nan
        prev_rows.append(rec)
    pd.DataFrame(prev_rows).to_csv(RES_DIR / "species_prevalence_by_cohort.csv", index=False)

    # 4. MetaCyc Pathway LEfSe & PERMANOVA (from self-contained Excel matrix)
    pw_xlsx = pd.read_excel(DATA_DIR / "MetaCyc_pathway_relative_abundance.xlsx")
    pw_names = pw_xlsx.iloc[1:, 0].astype(str).tolist()
    pw_mat = pw_xlsx.iloc[1:, 1:].copy()
    pw_mat.columns = [str(c).strip() for c in pw_mat.columns]
    pw_mat.index = pw_names
    avail_ids = [sid for sid in meta.index if sid in set(pw_mat.columns)]
    X_pw = pw_mat[avail_ids].apply(pd.to_numeric, errors="coerce").fillna(0.0).T
    y_pw = meta.loc[avail_ids, "Host_disease"]
    pw_prev = (X_pw > 0).mean(axis=0)
    X_pw = X_pw[pw_prev[pw_prev >= 0.10].index]
    print(f"MetaCyc pathways (>=10% prev): {X_pw.shape[1]} across n={len(X_pw)} samples")

    X_pw_1m = X_pw.T.div(X_pw.T.sum(axis=0).replace(0, 1.0), axis=1) * 1e6
    cd_pw = y_pw.index[y_pw == "CD"].tolist()
    uc_pw = y_pw.index[y_pw == "UC"].tolist()
    hc_pw = y_pw.index[y_pw == "HC"].tolist()

    pw_cd_hc = run_lefse_comparison(X_pw_1m, cd_pw, hc_pw, "CD", "HC", "CD_HC", hierarchical_species=False).rename(columns={"key": "pathway"})
    pw_uc_hc = run_lefse_comparison(X_pw_1m, uc_pw, hc_pw, "UC", "HC", "UC_HC", hierarchical_species=False).rename(columns={"key": "pathway"})
    pw_cd_uc = run_lefse_comparison(X_pw_1m, cd_pw, uc_pw, "CD", "UC", "CD_UC", hierarchical_species=False).rename(columns={"key": "pathway"})
    diff_pw = pw_cd_hc.merge(pw_uc_hc, on="pathway").merge(pw_cd_uc, on="pathway")
    diff_pw.to_csv(RES_DIR / "diff_pathways_dedup.csv", index=False)

    pw_cd_sig = (diff_pw["CD_HC_fdr"] < 0.05) & (diff_pw["CD_HC_LDA"] > 2.0)
    pw_uc_sig = (diff_pw["UC_HC_fdr"] < 0.05) & (diff_pw["UC_HC_LDA"] > 2.0)
    pw_du_sig = (diff_pw["CD_UC_fdr"] < 0.05) & (diff_pw["CD_UC_LDA"] > 2.0)
    print(
        f"Pathway LEfSe: CD vs HC={int(pw_cd_sig.sum())}, UC vs HC={int(pw_uc_sig.sum())}, "
        f"Direct CD vs UC={int(pw_du_sig.sum())} ({diff_pw.loc[pw_du_sig, 'CD_UC_Enriched'].value_counts().to_dict()})"
    )

    pw_bc = np.nan_to_num(squareform(pdist(X_pw.values, metric="braycurtis")), nan=0.0)
    r2_o, f_o, p_o = permanova(pw_bc, y_pw.values, n_perm=999, seed=42)
    D2_pw = pw_bc ** 2
    G_pw = -0.5 * (D2_pw - D2_pw.mean(axis=1, keepdims=True) - D2_pw.mean(axis=0, keepdims=True) + D2_pw.mean())
    ev_pw = np.linalg.eigvalsh(G_pw)[::-1]
    pos_pw = ev_pw[ev_pw > 0]
    pw_pc_pct = pos_pw[:2] / pos_pw.sum() * 100.0
    pair_perm = {}
    for a, b in [("CD", "HC"), ("UC", "HC"), ("CD", "UC")]:
        m_ab = y_pw.isin([a, b]).values
        ra, fa, pa = permanova(pw_bc[np.ix_(m_ab, m_ab)], y_pw.values[m_ab], n_perm=999, seed=42)
        pair_perm[f"{a}_vs_{b}"] = {"R2": ra, "F": fa, "P": pa, "N": int(m_ab.sum())}
    pw_perm_out = {
        "n_subjects": int(len(X_pw)),
        "n_pathways": int(X_pw.shape[1]),
        "pcoa_var_pct": [float(pw_pc_pct[0]), float(pw_pc_pct[1])],
        "overall": {"R2": r2_o, "F": f_o, "P": p_o},
        "pairwise": pair_perm,
    }
    with open(RES_DIR / "pathway_permanova.json", "w") as f:
        json.dump(pw_perm_out, f, indent=2)
    print(f"Pathway PERMANOVA: R2={r2_o:.4f}, F={f_o:.2f}, P={p_o:.4f} | PCoA1={pw_pc_pct[0]:.2f}%, PCoA2={pw_pc_pct[1]:.2f}%")

    # 5. Co-occurrence Networks
    cd_cand = diff_sp.loc[cd_sig_m, "species"].tolist()
    uc_cand = diff_sp.loc[uc_sig_m, "species"].tolist()
    net_cd = build_network_stats(X.loc[y == "CD"], "CD", cd_cand, rho_thresh=0.30)
    net_uc = build_network_stats(X.loc[y == "UC"], "UC", uc_cand, rho_thresh=0.30)
    with open(RES_DIR / "network_metrics.json", "w") as f:
        json.dump({"CD": net_cd, "UC": net_uc, "pcoa_var_pct": [float(pcoa_var[0]), float(pcoa_var[1])], "nmds_stress": nmds_stress}, f, indent=2)
    print(f"Networks -> CD: {net_cd['n_connected_nodes']} nodes, {net_cd['n_edges']} edges | UC: {net_uc['n_connected_nodes']} nodes, {net_uc['n_edges']} edges")


if __name__ == "__main__":
    main()
