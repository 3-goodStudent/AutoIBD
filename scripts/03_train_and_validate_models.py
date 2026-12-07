"""Step 3: Two-Stage 14-Algorithm ML Benchmark, Cross-Cohort LOCO, External HMP2,
Sensitivity Analyses, TreeSHAP, and Standalone Model Serialization.

Reads strictly from self-contained `datasets/` and `results/diff_species_dedup.csv`:
  - `datasets/sample_metadata.xlsx` (`Development_1086`, `External_HMP2_124`)
  - `datasets/IBD_vs_HC_species_relative_abundance.xlsx` (215 species x 1,086 dev)
  - `datasets/External_HMP2_124_species_relative_abundance.xlsx` (215 species x 124 ext)

Usage:
  python scripts/03_train_and_validate_models.py               # Full benchmark + model export
  python scripts/03_train_and_validate_models.py --verify-only # Fast verification of saved .pkl models
"""

import argparse
import ast
import json
from pathlib import Path
import pickle
import warnings

from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy import stats
import shap
import sklearn
from sklearn import discriminant_analysis, ensemble, linear_model, naive_bayes, neighbors, neural_network, svm
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "datasets"
RES_DIR = REPO_ROOT / "results"
MODEL_DIR = REPO_ROOT / "model"


class PrevalenceFilter(BaseEstimator, TransformerMixin):
    """Leak-free prevalence filter fitted strictly on training folds."""

    def __init__(self, min_prev: float = 0.10):
        self.min_prev = min_prev

    def fit(self, X, y=None):
        arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        prev = (arr > 0).mean(axis=0)
        self.mask_ = prev >= self.min_prev
        if not np.any(self.mask_):
            self.mask_ = np.ones(arr.shape[1], dtype=bool)
        if isinstance(X, pd.DataFrame):
            self.feature_names_out_ = np.array(X.columns)[self.mask_].tolist()
        else:
            self.feature_names_out_ = [f"f{i}" for i in np.where(self.mask_)[0]]
        return self

    def transform(self, X):
        arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return arr[:, self.mask_]


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    auc_val = float(roc_auc_score(y_true, y_prob))
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, y_prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return auc_val, float(lo), float(hi)


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc_val, auc_lo, auc_hi = bootstrap_auc_ci(y_true, y_prob, n_boot=n_boot, seed=RANDOM_STATE)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    if (prec + rec) > 0:
        assert abs(f1 - (2 * prec * rec / (prec + rec))) < 1e-9
    return {
        "AUC": auc_val,
        "AUC_CI_low": auc_lo,
        "AUC_CI_high": auc_hi,
        "AUC_95CI": f"{auc_val:.3f} ({auc_lo:.3f}–{auc_hi:.3f})",
        "Accuracy": float(acc),
        "Precision": float(prec),
        "Recall_Sensitivity": float(rec),
        "Specificity": float(spec),
        "F1": float(f1),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "N": int(len(y_true)),
    }


def get_14_models(ratio: float) -> dict:
    """Define leak-free scikit-learn Pipelines for all 14 classifiers."""
    return {
        "XGBoost": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("clf", XGBClassifier(n_jobs=1, scale_pos_weight=ratio, eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__n_estimators": [200, 300, 400],
                "clf__max_depth": [4, 6, 8],
                "clf__learning_rate": [0.04, 0.06, 0.08],
            },
        },
        "LightGBM": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("clf", LGBMClassifier(n_jobs=1, scale_pos_weight=ratio, random_state=RANDOM_STATE, verbose=-1)),
            ]),
            "params": {
                "clf__num_leaves": [20, 40, 63],
                "clf__max_depth": [5, 7, 9],
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__min_child_samples": [10, 15, 20],
            },
        },
        "CatBoost": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("clf", CatBoostClassifier(verbose=0, thread_count=1, auto_class_weights="Balanced", random_seed=RANDOM_STATE)),
            ]),
            "params": {
                "clf__iterations": [300, 500],
                "clf__depth": [5, 6, 7],
                "clf__learning_rate": [0.05, 0.08],
            },
        },
        "RandomForest": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("clf", ensemble.RandomForestClassifier(n_jobs=1, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__n_estimators": [300, 500],
                "clf__max_depth": [10, 15, 20],
                "clf__min_samples_split": [3, 5, 7],
            },
        },
        "HistGBM": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("clf", ensemble.HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__max_iter": [200, 300, 400],
                "clf__learning_rate": [0.05, 0.1, 0.15],
                "clf__max_depth": [5, 7, 9],
            },
        },
        "ExtraTrees": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("clf", ensemble.ExtraTreesClassifier(n_jobs=1, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [12, 16, 20],
                "clf__min_samples_split": [2, 3, 5],
            },
        },
        "AdaBoost": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("clf", ensemble.AdaBoostClassifier(random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__n_estimators": [200, 400, 600],
                "clf__learning_rate": [0.05, 0.1, 0.3],
            },
        },
        "Logistic": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("scaler", StandardScaler()),
                ("clf", linear_model.LogisticRegression(penalty="elasticnet", class_weight="balanced", solver="saga", max_iter=5000, random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__C": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0],
                "clf__l1_ratio": [0.0, 0.5, 1.0],
            },
        },
        "SVM": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("scaler", StandardScaler()),
                ("clf", svm.SVC(probability=True, class_weight="balanced", kernel="rbf", random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__C": [0.1, 0.5, 2.0, 5.0, 10.0],
                "clf__gamma": ["scale", "auto"],
            },
        },
        "KNN": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("scaler", StandardScaler()),
                ("clf", neighbors.KNeighborsClassifier(n_jobs=1)),
            ]),
            "params": {
                "clf__n_neighbors": [5, 7, 9, 11],
                "clf__weights": ["uniform", "distance"],
            },
        },
        "MLP": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("scaler", StandardScaler()),
                ("clf", neural_network.MLPClassifier(early_stopping=True, max_iter=500, random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__hidden_layer_sizes": [(64,), (128,), (64, 32)],
                "clf__alpha": [1e-4, 1e-3, 1e-2],
                "clf__learning_rate_init": [0.001, 0.005, 0.01],
            },
        },
        "GaussianNB": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("scaler", StandardScaler()),
                ("clf", naive_bayes.GaussianNB()),
            ]),
            "params": {
                "clf__var_smoothing": [1e-7, 1e-5, 1e-3, 1e-1],
            },
        },
        "SGD": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("scaler", StandardScaler()),
                ("clf", linear_model.SGDClassifier(loss="log_loss", penalty="elasticnet", class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__alpha": [1e-3, 1e-2, 1e-1, 1.0],
                "clf__l1_ratio": [0.0, 0.5, 1.0],
            },
        },
        "LDA": {
            "pipe": Pipeline([
                ("prev", PrevalenceFilter(0.10)),
                ("scaler", StandardScaler()),
                ("clf", discriminant_analysis.LinearDiscriminantAnalysis(solver="lsqr")),
            ]),
            "params": {
                "clf__shrinkage": ["auto", 0.05, 0.15, 0.35, 0.7],
            },
        },
    }


def benchmark_14_models(X_train, y_train, X_test, y_test, stage_name: str) -> tuple[pd.DataFrame, dict]:
    ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    models_cfg = get_14_models(ratio)
    rows = []
    fitted = {}
    inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    for name, cfg in models_cfg.items():
        search = RandomizedSearchCV(
            estimator=cfg["pipe"],
            param_distributions=cfg["params"],
            n_iter=10,
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        y_pred = best_pipe.predict(X_test)
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        m = compute_binary_metrics(y_test.values, y_pred, y_prob, n_boot=2000)
        m["Model"] = name
        m["Best_Params"] = str(search.best_params_)
        m["CV5_Mean_AUC"] = float(search.best_score_)
        rows.append(m)
        fitted[name] = best_pipe
        print(f"[{stage_name}] {name:12s} | Holdout AUC={m['AUC_95CI']} | Acc={m['Accuracy']:.3f} | F1={m['F1']:.3f}")

    df = pd.DataFrame(rows).sort_values("AUC", ascending=True).reset_index(drop=True)
    return df, fitted


def make_hgb_pipe() -> Pipeline:
    return Pipeline([
        ("prev", PrevalenceFilter(0.10)),
        ("clf", ensemble.HistGradientBoostingClassifier(max_iter=300, max_depth=7, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE)),
    ])


def compute_10fold_oof(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    oof_prob = np.zeros(len(X))
    oof_pred = np.zeros(len(X), dtype=int)
    for tr, va in skf.split(X, y):
        p = make_hgb_pipe()
        p.fit(X.iloc[tr], y.iloc[tr])
        oof_prob[va] = p.predict_proba(X.iloc[va])[:, 1]
        oof_pred[va] = p.predict(X.iloc[va])
    return pd.DataFrame({"y_true": y.values, "y_pred": oof_pred, "y_prob": oof_prob}, index=X.index)


def _eval_loco_task(bp: str, task: str, X_tr: pd.DataFrame, y_tr: pd.Series, X_te: pd.DataFrame, y_te: pd.Series) -> dict:
    pipe = make_hgb_pipe()
    pipe.fit(X_tr, y_tr)
    yp = pipe.predict_proba(X_te)[:, 1]
    yh = pipe.predict(X_te)
    m = compute_binary_metrics(y_te.values, yh, yp, n_boot=2000)
    return {"Cohort": bp, "Task": task, "Model": "HistGBM", "Features": "RawRelAbund", **m}


def _eval_geo_seed(seed_i: int, grp_a_ids: list, grp_b_ids: list, meta: pd.DataFrame, X_all: pd.DataFrame, y1_all: pd.Series, y_3class: pd.Series) -> tuple[float, float]:
    larger_ids, smaller_ids = (grp_a_ids, grp_b_ids) if len(grp_a_ids) >= len(grp_b_ids) else (grp_b_ids, grp_a_ids)
    sub_large = meta.loc[larger_ids]
    sampled_large, _ = train_test_split(sub_large.index, train_size=len(smaller_ids), stratify=sub_large["Host_disease"], random_state=RANDOM_STATE + seed_i)
    bal_ids = list(smaller_ids) + list(sampled_large)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    y_bal1 = y1_all.loc[bal_ids]
    oof_p1 = np.zeros(len(bal_ids))
    for tr, va in skf.split(X_all.loc[bal_ids], y_bal1):
        p = make_hgb_pipe()
        p.fit(X_all.loc[bal_ids].iloc[tr], y_bal1.iloc[tr])
        oof_p1[va] = p.predict_proba(X_all.loc[bal_ids].iloc[va])[:, 1]

    bal_ibd = [i for i in bal_ids if y_3class.loc[i] in ("CD", "UC")]
    y_bal2 = (y_3class.loc[bal_ibd] == "CD").astype(int)
    oof_p2 = np.zeros(len(bal_ibd))
    for tr, va in skf.split(X_all.loc[bal_ibd], y_bal2):
        p = make_hgb_pipe()
        p.fit(X_all.loc[bal_ibd].iloc[tr], y_bal2.iloc[tr])
        oof_p2[va] = p.predict_proba(X_all.loc[bal_ibd].iloc[va])[:, 1]
    return float(roc_auc_score(y_bal1, oof_p1)), float(roc_auc_score(y_bal2, oof_p2))


def load_ml_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = pd.read_excel(DATA_DIR / "sample_metadata.xlsx", sheet_name="Development_1086")
    meta["SampleID"] = meta["SampleID"].astype(str).str.strip()
    meta = meta.set_index("SampleID")

    meta_ext = pd.read_excel(DATA_DIR / "sample_metadata.xlsx", sheet_name="External_HMP2_124")
    meta_ext["SampleID"] = meta_ext["SampleID"].astype(str).str.strip()
    meta_ext = meta_ext.set_index("SampleID")
    assert set(meta.index).isdisjoint(set(meta_ext.index))
    assert set(meta["subject_id"]).isdisjoint(set(meta_ext["subject_id"]))

    def _read_abund(path: Path, sample_ids) -> pd.DataFrame:
        df = pd.read_excel(path)
        sp_short = [str(s).split("s__")[-1].strip() for s in df.iloc[1:, 0]]
        mat = df.iloc[1:, 1:].copy()
        mat.columns = [str(c).strip() for c in mat.columns]
        mat.index = sp_short
        return mat.apply(pd.to_numeric, errors="coerce").fillna(0.0)[sample_ids].T

    X_all = _read_abund(DATA_DIR / "IBD_vs_HC_species_relative_abundance.xlsx", meta.index)
    X_ext = _read_abund(DATA_DIR / "External_HMP2_124_species_relative_abundance.xlsx", meta_ext.index)
    assert X_all.shape == (1086, 215), f"Unexpected X_all shape: {X_all.shape}"
    assert list(X_ext.columns) == list(X_all.columns), "External HMP2 feature order mismatch!"
    return meta, meta_ext, X_all, X_ext


def export_standalone_models(
    X_all: pd.DataFrame,
    train_idx,
    test_idx,
    tr_ibd,
    te_ibd,
    best1_name: str,
    best1_pipe: Pipeline,
    row1: pd.Series,
    best2_name: str,
    best2_pipe: Pipeline,
    row2: pd.Series,
    n_ext: int,
) -> None:
    """Export zero-custom-dependency scikit-learn Pipelines using ColumnTransformer."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    keep1_cols = best1_pipe.named_steps["prev"].feature_names_out_
    keep1_idx = [list(X_all.columns).index(c) for c in keep1_cols]
    ct1 = ColumnTransformer([("prev_ge10", "passthrough", keep1_idx)], remainder="drop")
    ct1.fit(X_all.loc[train_idx].values)
    pipe1_export = Pipeline([("prev", ct1), ("clf", best1_pipe.named_steps["clf"])])

    keep2_cols = best2_pipe.named_steps["prev"].feature_names_out_
    keep2_idx = [list(X_all.columns).index(c) for c in keep2_cols]
    ct2 = ColumnTransformer([("prev_ge10", "passthrough", keep2_idx)], remainder="drop")
    ct2.fit(X_all.loc[tr_ibd].values)
    pipe2_export = Pipeline([("prev", ct2), ("clf", best2_pipe.named_steps["clf"])])

    with open(MODEL_DIR / "IBD_vs_HC_best_model.pkl", "wb") as f:
        pickle.dump(pipe1_export, f)
    with open(MODEL_DIR / "CD_vs_UC_best_model.pkl", "wb") as f:
        pickle.dump(pipe2_export, f)

    model_meta = {
        "scikit_learn_version": sklearn.__version__,
        "development_samples": int(len(X_all)),
        "external_hmp2_samples": int(n_ext),
        "n_train_s1": int(len(train_idx)),
        "n_test_s1": int(len(test_idx)),
        "n_train_s2": int(len(tr_ibd)),
        "n_test_s2": int(len(te_ibd)),
        "input_species_order_215": list(X_all.columns),
        "stage1_model": {
            "algorithm": best1_name,
            "best_params": ast.literal_eval(str(row1["Best_Params"])),
            "n_kept_features": int(len(keep1_cols)),
            "auc": float(row1["AUC"]),
            "accuracy": float(row1["Accuracy"]),
            "f1": float(row1["F1"]),
        },
        "stage2_model": {
            "algorithm": best2_name,
            "best_params": ast.literal_eval(str(row2["Best_Params"])),
            "n_kept_features": int(len(keep2_cols)),
            "auc": float(row2["AUC"]),
            "accuracy": float(row2["Accuracy"]),
            "f1": float(row2["F1"]),
        },
    }
    with open(MODEL_DIR / "model_metadata.json", "w") as f:
        json.dump(model_meta, f, indent=2)


def verify_existing_models() -> None:
    """Fast check verifying saved .pkl models and external HMP2 validation match results/ bit-for-bit."""
    meta, meta_ext, X_all, X_ext = load_ml_datasets()
    y_3class = meta["Host_disease"]
    train_idx, test_idx = train_test_split(meta.index, test_size=0.20, stratify=y_3class, random_state=RANDOM_STATE)
    y1_all = (y_3class != "HC").astype(int)
    te_ibd = [i for i in test_idx if y_3class.loc[i] in ("CD", "UC")]
    y2_te = (y_3class.loc[te_ibd] == "CD").astype(int)

    t2 = pd.read_csv(RES_DIR / "table2_stage1_14models.csv")
    t3 = pd.read_csv(RES_DIR / "table3_stage2_14models.csv")
    row1, row2 = t2.iloc[-1], t3.iloc[-1]

    with open(MODEL_DIR / "IBD_vs_HC_best_model.pkl", "rb") as f:
        m1 = pickle.load(f)
    with open(MODEL_DIR / "CD_vs_UC_best_model.pkl", "rb") as f:
        m2 = pickle.load(f)

    auc1 = float(roc_auc_score(y1_all.loc[test_idx], m1.predict_proba(X_all.loc[test_idx].values)[:, 1]))
    auc2 = float(roc_auc_score(y2_te, m2.predict_proba(X_all.loc[te_ibd].values)[:, 1]))
    assert abs(auc1 - float(row1["AUC"])) < 1e-6, f"Stage 1 AUC mismatch: {auc1} vs {row1['AUC']}"
    assert abs(auc2 - float(row2["AUC"])) < 1e-6, f"Stage 2 AUC mismatch: {auc2} vs {row2['AUC']}"

    with open(RES_DIR / "external_hmp2_124.json") as f:
        ext_json = json.load(f)
    ibd_idx = meta.index[y_3class.isin(["CD", "UC"])]
    ext_ibd_idx = meta_ext.index[meta_ext["Host_disease"].isin(["CD", "UC"])]
    y1_ext = (meta_ext["Host_disease"] != "HC").astype(int)
    y2_ext = (meta_ext.loc[ext_ibd_idx, "Host_disease"] == "CD").astype(int)

    p1_ext = get_14_models(float((y1_all == 0).sum() / (y1_all == 1).sum()))[row1["Model"]]["pipe"]
    p1_ext.set_params(**ast.literal_eval(str(row1["Best_Params"])))
    p1_ext.fit(X_all, y1_all)
    ext_auc1 = float(roc_auc_score(y1_ext, p1_ext.predict_proba(X_ext)[:, 1]))

    y2_dev = (y_3class.loc[ibd_idx] == "CD").astype(int)
    p2_ext = get_14_models(float((y2_dev == 0).sum() / (y2_dev == 1).sum()))[row2["Model"]]["pipe"]
    p2_ext.set_params(**ast.literal_eval(str(row2["Best_Params"])))
    p2_ext.fit(X_all.loc[ibd_idx], y2_dev)
    ext_auc2 = float(roc_auc_score(y2_ext, p2_ext.predict_proba(X_ext.loc[ext_ibd_idx])[:, 1]))

    assert abs(ext_auc1 - float(ext_json["Stage1"][row1["Model"]]["AUC"])) < 1e-6
    assert abs(ext_auc2 - float(ext_json["Stage2"][row2["Model"]]["AUC"])) < 1e-6
    print(
        f"Verified standalone models ({sklearn.__version__}) -> "
        f"Holdout S1 AUC={auc1:.6f}, S2 AUC={auc2:.6f} | "
        f"External HMP2 (n=124/64) S1 AUC={ext_auc1:.6f}, S2 AUC={ext_auc2:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoIBD two-stage ML benchmark, external validation, and SHAP.")
    parser.add_argument("--verify-only", action="store_true", help="Verify saved .pkl models against held-out and HMP2 datasets.")
    args = parser.parse_args()

    if args.verify_only:
        verify_existing_models()
        return

    RES_DIR.mkdir(parents=True, exist_ok=True)
    meta, meta_ext, X_all, X_ext_hmp2 = load_ml_datasets()
    y_3class = meta["Host_disease"]
    y1_all = (y_3class != "HC").astype(int)
    y_ext_3class = meta_ext["Host_disease"]
    y1_ext = (y_ext_3class != "HC").astype(int)

    train_idx, test_idx = train_test_split(meta.index, test_size=0.20, stratify=y_3class, random_state=RANDOM_STATE)
    t2_df, fitted_s1 = benchmark_14_models(X_all.loc[train_idx], y1_all.loc[train_idx], X_all.loc[test_idx], y1_all.loc[test_idx], "Stage1_IBD_vs_HC")
    t2_df.to_csv(RES_DIR / "table2_stage1_14models.csv", index=False)

    tr_ibd = [i for i in train_idx if y_3class.loc[i] in ("CD", "UC")]
    te_ibd = [i for i in test_idx if y_3class.loc[i] in ("CD", "UC")]
    y2_ibd = (y_3class.loc[tr_ibd + te_ibd] == "CD").astype(int)
    t3_df, fitted_s2 = benchmark_14_models(X_all.loc[tr_ibd], y2_ibd.loc[tr_ibd], X_all.loc[te_ibd], y2_ibd.loc[te_ibd], "Stage2_CD_vs_UC")
    t3_df.to_csv(RES_DIR / "table3_stage2_14models.csv", index=False)

    best1_name, best2_name = str(t2_df.iloc[-1]["Model"]), str(t3_df.iloc[-1]["Model"])
    best1, best2 = fitted_s1[best1_name], fitted_s2[best2_name]
    export_standalone_models(
        X_all, train_idx, test_idx, tr_ibd, te_ibd,
        best1_name, best1, t2_df.iloc[-1],
        best2_name, best2, t3_df.iloc[-1],
        len(meta_ext),
    )

    oof1_df = compute_10fold_oof(X_all, y1_all)
    ibd_idx = meta.index[y_3class.isin(["CD", "UC"])]
    oof2_df = compute_10fold_oof(X_all.loc[ibd_idx], (y_3class.loc[ibd_idx] == "CD").astype(int))

    ext_ibd_idx = meta_ext.index[y_ext_3class.isin(["CD", "UC"])]
    y2_ext_ibd = (y_ext_3class.loc[ext_ibd_idx] == "CD").astype(int)
    y2_dev_ibd = (y_3class.loc[ibd_idx] == "CD").astype(int)

    ext_hmp2_res = {
        "n_total": int(len(meta_ext)),
        "n_hc": int((y_ext_3class == "HC").sum()),
        "n_cd": int((y_ext_3class == "CD").sum()),
        "n_uc": int((y_ext_3class == "UC").sum()),
        "Stage1": {},
        "Stage2": {},
    }
    for m_nm in sorted({best1_name, "CatBoost", "RandomForest", "HistGBM"}):
        p_full = clone(fitted_s1[m_nm]).fit(X_all, y1_all)
        ext_hmp2_res["Stage1"][m_nm] = compute_binary_metrics(y1_ext.values, p_full.predict(X_ext_hmp2), p_full.predict_proba(X_ext_hmp2)[:, 1], n_boot=2000)
    for m_nm in sorted({best2_name, "CatBoost", "RandomForest", "HistGBM"}):
        p_full = clone(fitted_s2[m_nm]).fit(X_all.loc[ibd_idx], y2_dev_ibd)
        ext_hmp2_res["Stage2"][m_nm] = compute_binary_metrics(y2_ext_ibd.values, p_full.predict(X_ext_hmp2.loc[ext_ibd_idx]), p_full.predict_proba(X_ext_hmp2.loc[ext_ibd_idx])[:, 1], n_boot=2000)
    with open(RES_DIR / "external_hmp2_124.json", "w") as f:
        json.dump(ext_hmp2_res, f, indent=2)

    ext_rows = [
        {"Cohort": "External_HMP2_124", "Task": "Stage1_IBD_vs_HC", "Model": "HistGBM", "Features": "RawRelAbund", **ext_hmp2_res["Stage1"]["HistGBM"]},
        {"Cohort": "External_HMP2_124", "Task": "Stage2_CD_vs_UC", "Model": "HistGBM", "Features": "RawRelAbund", **ext_hmp2_res["Stage2"]["HistGBM"]},
    ]
    loco_jobs = []
    for bp in ["PRJEB15371", "PRJNA400072", "PRJEB1220", "PRJNA429990"]:
        te_mask = meta["BioProjectID"] == bp
        tr_mask = ~te_mask
        assert set(meta.loc[tr_mask, "subject_id"]).isdisjoint(set(meta.loc[te_mask, "subject_id"]))
        loco_jobs.append((bp, "Stage1_IBD_vs_HC", X_all.loc[tr_mask], y1_all.loc[tr_mask], X_all.loc[te_mask], y1_all.loc[te_mask]))
        te_ibd_bp = meta.index[te_mask & y_3class.isin(["CD", "UC"])]
        tr_ibd_bp = meta.index[tr_mask & y_3class.isin(["CD", "UC"])]
        y2_te = (y_3class.loc[te_ibd_bp] == "CD").astype(int)
        if y2_te.nunique() == 2:
            loco_jobs.append((bp, "Stage2_CD_vs_UC", X_all.loc[tr_ibd_bp], (y_3class.loc[tr_ibd_bp] == "CD").astype(int), X_all.loc[te_ibd_bp], y2_te))
    loco_rows = Parallel(n_jobs=6)(delayed(_eval_loco_task)(*job) for job in loco_jobs)
    pd.DataFrame(ext_rows + loco_rows).to_csv(RES_DIR / "loco_validation.csv", index=False)

    sens = {"protocol": {"model": "HistGBM", "cv_folds": 10}}
    western_ids = meta.index[meta["Country"] != "China"].tolist()
    asian_ids = meta.index[meta["Country"] == "China"].tolist()
    west_res = Parallel(n_jobs=6)(delayed(_eval_geo_seed)(s, western_ids, asian_ids, meta, X_all, y1_all, y_3class) for s in range(10))
    sens["western_vs_asian_10seeds"] = {
        "model": "HistGBM",
        "cv_folds": 10,
        "n_asian_fixed": len(asian_ids),
        "n_western_sampled_per_seed": min(len(western_ids), len(asian_ids)),
        "balanced_total_n": 2 * min(len(western_ids), len(asian_ids)),
        "stage1_auc_mean_sd": [float(np.mean([r[0] for r in west_res])), float(np.std([r[0] for r in west_res]))],
        "stage2_auc_mean_sd": [float(np.mean([r[1] for r in west_res])), float(np.std([r[1] for r in west_res]))],
    }

    usa_ids = meta.index[meta["Country"] == "USA"].tolist()
    non_usa_ids = meta.index[meta["Country"] != "USA"].tolist()
    usa_res = Parallel(n_jobs=6)(delayed(_eval_geo_seed)(s, usa_ids, non_usa_ids, meta, X_all, y1_all, y_3class) for s in range(10))
    n_usa_bal = min(len(usa_ids), len(non_usa_ids))
    sens["usa_vs_non_usa_10seeds"] = {
        "model": "HistGBM",
        "cv_folds": 10,
        "n_usa_fixed": n_usa_bal if len(usa_ids) <= len(non_usa_ids) else len(usa_ids),
        "n_non_usa_sampled_per_seed": n_usa_bal,
        "balanced_total_n": 2 * n_usa_bal,
        "stage1_auc_mean_sd": [float(np.mean([r[0] for r in usa_res])), float(np.std([r[0] for r in usa_res]))],
        "stage2_auc_mean_sd": [float(np.mean([r[1] for r in usa_res])), float(np.std([r[1] for r in usa_res]))],
    }

    oof1_meta = meta.join(oof1_df)
    oof2_meta = meta.loc[ibd_idx].join(oof2_df)
    strata_res = {"Stage1": {}, "Stage2": {}}
    for stage_lbl, odf in [("Stage1", oof1_meta), ("Stage2", oof2_meta)]:
        for sx in ["Male", "Female"]:
            sub = odf[odf["Sex"].astype(str).str.strip().str.lower() == sx.lower()]
            if sub["y_true"].nunique() == 2:
                strata_res[stage_lbl][f"Sex_{sx}"] = {"n": len(sub), "auc": float(roc_auc_score(sub["y_true"], sub["y_prob"])), "acc": float(accuracy_score(sub["y_true"], sub["y_pred"]))}
        ages = pd.to_numeric(odf["Age"], errors="coerce")
        for lbl, mask in [("Age_<18", ages < 18), ("Age_18_40", (ages >= 18) & (ages <= 40)), ("Age_>40", ages > 40)]:
            sub = odf[mask]
            if len(sub) >= 10 and sub["y_true"].nunique() == 2:
                strata_res[stage_lbl][lbl] = {"n": len(sub), "auc": float(roc_auc_score(sub["y_true"], sub["y_prob"])), "acc": float(accuracy_score(sub["y_true"], sub["y_pred"]))}
        for bp, grp in odf.groupby("BioProjectID"):
            rec = {"n": len(grp), "acc": float(accuracy_score(grp["y_true"], grp["y_pred"]))}
            if grp["y_true"].nunique() == 2:
                rec["auc"] = float(roc_auc_score(grp["y_true"], grp["y_prob"]))
            if stage_lbl == "Stage1":
                hc_sub = grp[grp["y_true"] == 0]
                hc_n, hc_fp = int(len(hc_sub)), int((hc_sub["y_pred"] == 1).sum())
                rec.update({"hc_n": hc_n, "hc_fp": hc_fp, "hc_fpr": float(hc_fp / hc_n) if hc_n > 0 else None})
            strata_res[stage_lbl][f"Cohort_{bp}"] = rec
    sens["oof_stratification"] = strata_res
    sens["full_cohort_oof"] = {
        "model": "HistGBM",
        "cv_folds": 10,
        "stage1_n": int(len(oof1_df)),
        "stage1_oof_auc": float(roc_auc_score(oof1_df["y_true"], oof1_df["y_prob"])),
        "stage2_n": int(len(oof2_df)),
        "stage2_oof_auc": float(roc_auc_score(oof2_df["y_true"], oof2_df["y_prob"])),
    }
    with open(RES_DIR / "sensitivity_analyses.json", "w") as f:
        json.dump(sens, f, indent=2)

    diff_sp = pd.read_csv(RES_DIR / "diff_species_dedup.csv").set_index("species")

    def extract_shap_top20(model_name: str, pipe, Xte: pd.DataFrame, pos_lbl: str) -> pd.DataFrame:
        prev_step = pipe.named_steps["prev"]
        X_trans = prev_step.transform(Xte)
        feat_names = prev_step.feature_names_out_
        sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(X_trans)
        if isinstance(sv, list):
            sv = sv[1]
        elif getattr(sv, "ndim", 2) == 3:
            sv = sv[:, :, 1]
        mean_abs = np.abs(sv).mean(axis=0)
        rows = []
        for j, fname in enumerate(feat_names):
            rho_s, _ = stats.spearmanr(X_trans[:, j], sv[:, j])
            bcls = diff_sp.loc[fname, "Biomarker_Class"] if fname in diff_sp.index else "Unknown"
            rows.append({
                "Model": model_name,
                "species": fname,
                "mean_abs_SHAP": float(mean_abs[j]),
                "spearman_abund_vs_SHAP": float(0.0 if np.isnan(rho_s) else rho_s),
                "higher_abund_pushes_toward": pos_lbl if (rho_s or 0) > 0 else ("HC" if pos_lbl == "IBD" else "UC"),
                "Biomarker_Class": bcls,
            })
        return pd.DataFrame(rows).sort_values("mean_abs_SHAP", ascending=False).head(20).reset_index(drop=True)

    extract_shap_top20(best1_name, best1, X_all.loc[test_idx], "IBD").to_csv(RES_DIR / "shap_top20_stage1.csv", index=False)
    shap_s2_best = extract_shap_top20(best2_name, best2, X_all.loc[te_ibd], "CD")
    if best2_name != "CatBoost":
        pd.concat([shap_s2_best, extract_shap_top20("CatBoost", fitted_s2["CatBoost"], X_all.loc[te_ibd], "CD")], ignore_index=True).to_csv(
            RES_DIR / "shap_top20_stage2.csv", index=False
        )
    else:
        shap_s2_best.to_csv(RES_DIR / "shap_top20_stage2.csv", index=False)
    print("Completed full 14-model benchmark, external/LOCO validation, sensitivity analyses, SHAP, and .pkl export.")


if __name__ == "__main__":
    main()
