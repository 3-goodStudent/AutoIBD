# AutoIBD

Self-contained metagenomic analysis pipelines, per-figure publication plotting scripts (**Figures 1–7** and **Supplementary Figures S1–S5**), curated datasets, and standalone two-stage diagnostic classifiers for inflammatory bowel disease (IBD) and subtype (CD vs. UC) diagnostics.

- **Repository**: https://github.com/3-goodStudent/AutoIBD
- **Interactive Clinical Demonstrator**: https://autoibd111.streamlit.app/ *(research evaluation prototype pending prospective multi-center clinical validation)*

---

## Study & Model Summary

| Component | Scope / Configuration | Key Verified Results |
| :--- | :--- | :--- |
| **Development Cohort** | `n = 1,086` shotgun metagenomes (`399 CD`, `348 UC`, `339 HC`) across 6 public ENA/SRA BioProjects (`PRJNA429990`, `PRJEB15371`, `PRJNA400072`, `PRJNA398089`, `PRJEB1220`, `PRJNA389280`) | `215` prevalent species (`≥10%`); `389` prevalent unstratified MetaCyc pathways (`≥10%`) |
| **Stage 1 (`IBD vs. HC`)** | 14 classifiers, 10-fold stratified CV + in-fold prevalence filter (`≥10%`), held-out test `n = 218` (`150 IBD`, `68 HC`) | **HistGBM**: AUC = `0.956 (0.921–0.983)`, Acc = `0.917`, Prec = `0.923`, Sens = `0.960`, Spec = `0.824`, F1 = `0.941` |
| **Stage 2 (`CD vs. UC`)** | 14 classifiers on confirmed IBD (`n = 747`), 10-fold stratified CV, held-out test `n = 150` (`80 CD`, `70 UC`) | **HistGBM**: AUC = `0.961 (0.933–0.984)`, Acc = `0.900`, Prec = `0.922`, CD Sens = `0.888`, UC Spec = `0.914`, F1 = `0.904` |
| **Cross-Cohort LOCO (`HistGBM`)** | Strict leave-one-cohort-out transfer on raw relative abundances | Stage 1: `PRJEB15371` AUC `0.922`, `PRJNA400072` AUC `0.867` (Acc `82.0%`), `PRJNA429990` AUC `0.762`, `PRJEB1220` AUC `0.712`<br>Stage 2: `PRJEB1220` AUC `0.946` (Acc `88.1%`), `PRJNA400072` AUC `0.780` (Acc `73.7%`), `PRJNA429990` AUC `0.639` |

---

## Repository Structure

```text
AutoIBD/
├── README.md
├── requirements.txt                                        # Pinned Python dependencies (scikit-learn==1.5.2)
├── .gitignore
├── datasets/                                               # Self-contained curated matrices (zero external path dependencies)
│   ├── sample_metadata.xlsx                                # Sheets: Development_1086, External_HMP2_124, Cohort_Summary_Table1
│   ├── IBD_vs_HC_species_relative_abundance.xlsx           # 215 prevalent species (MetaPhlAn 4 lineage) x 1,086 dev samples
│   ├── CD_vs_UC_species_relative_abundance.xlsx            # 215 prevalent species x 747 dev IBD samples
│   ├── External_HMP2_124_species_relative_abundance.xlsx   # 215 prevalent species x 124 unseen external HMP2 samples
│   ├── MetaCyc_pathway_relative_abundance.xlsx             # 389 prevalent unstratified MetaCyc pathways (HUMAnN 3)
│   ├── shared_species.xlsx                                 # 82 shared IBD biomarkers (70 depleted, 12 enriched; BH-FDR < 0.05, LDA > 2.0)
│   └── distinct_species.xlsx                               # 57 non-shared subtype-distinct & 92 direct CD vs. UC biomarkers
├── scripts/
│   ├── 00_biobakery_preprocessing.sh                       # Upstream FASTQ -> Trimmomatic v0.39 -> KneadData v0.12.0 -> MetaPhlAn 4 -> HUMAnN 3
│   ├── 01_curate_cohorts.py                                # Cohort metadata verification, HMP2 disjointness checks & Table 1 summary
│   ├── 02_statistical_and_network_analysis.py              # Alpha/beta diversity, NMDS/PCoA/PERMANOVA, Segata LEfSe & Spearman networks
│   ├── 03_train_and_validate_models.py                     # 14-model 10-fold CV benchmark, LOCO, HMP2, sensitivity, TreeSHAP & .pkl export
│   └── figures/                                            # Standalone per-figure 300 DPI TIFF/PNG scripts
│       ├── _common.py
│       ├── plot_figure1_workflow.py
│       ├── plot_figure2_diversity.py
│       ├── plot_figure3_lefse_species.py
│       ├── plot_figure4_prevalence_network.py
│       ├── plot_figure5_pathways.py
│       ├── plot_figure6_stage1_ml.py
│       ├── plot_figure7_stage2_ml.py
│       └── plot_supp_figures.py
├── results/                                                # Precomputed statistical, LEfSe, network, ML, LOCO, sensitivity & SHAP outputs
├── model/                                                  # Verified standalone scikit-learn==1.5.2 pipelines & metadata
│   ├── IBD_vs_HC_best_model.pkl
│   ├── CD_vs_UC_best_model.pkl
│   └── model_metadata.json
└── figures/
    └── supplementary/
        ├── Supplementary Figure S4.png                     # Stage 1 Top 20 TreeSHAP feature dependence grid
        └── Supplementary Figure S5.png                     # Stage 2 Top 20 TreeSHAP feature dependence grid
```

---

## Installation

1. **Python environment** (Python 3.10+ with `scikit-learn==1.5.2` pinned for `.pkl` compatibility):
   ```bash
   git clone https://github.com/3-goodStudent/AutoIBD.git
   cd AutoIBD
   pip install -r requirements.txt
   ```
2. **R requirement (for `02_statistical_and_network_analysis.py` only)**: R with the base `MASS` package (`Rscript` on `PATH`) for exact 30-bootstrap Segata LEfSe `MASS::lda` scoring.

---

## Reproducing All Analyses & Figures

### 1. Upstream Metagenomic Preprocessing (Optional, from raw ENA FASTQ)
```bash
bash scripts/00_biobakery_preprocessing.sh \
  --fastq-dir /path/to/ena_fastq \
  --out-dir /path/to/biobakery_out \
  --kneaddata-db /path/to/hg37dec_v0.1 \
  --metaphlan-db /path/to/metaphlan4_db \
  --threads 16
```

### 2. Cohort Verification, Statistical/Network Analyses & Model Training
```bash
# Step 1: Verify cohort disjointness and regenerate Table 1 summary
python scripts/01_curate_cohorts.py

# Step 2: Diversity, NMDS/PCoA/PERMANOVA, 3-way Segata LEfSe (species & pathways), networks
python scripts/02_statistical_and_network_analysis.py

# Step 3a: Fast verification of archived standalone .pkl models (~3 seconds)
python scripts/03_train_and_validate_models.py --verify-only

# Step 3b: Full 14-model 10-fold CV retraining, LOCO, HMP2, sensitivity analyses & TreeSHAP
python scripts/03_train_and_validate_models.py
```

### 3. Reproducing Main & Supplementary Figures (300 DPI TIFF & PNG)
All figure scripts run directly from `datasets/` and `results/` and write to `figures/main/` and `figures/supplementary/`:
```bash
python scripts/figures/plot_figure1_workflow.py
python scripts/figures/plot_figure2_diversity.py
python scripts/figures/plot_figure3_lefse_species.py
python scripts/figures/plot_figure4_prevalence_network.py
python scripts/figures/plot_figure5_pathways.py
python scripts/figures/plot_figure6_stage1_ml.py
python scripts/figures/plot_figure7_stage2_ml.py
python scripts/figures/plot_supp_figures.py          # Generates S1–S5 (or pass --only S4 S5)
```

---

## Standalone Inference Example

```python
import json
import pickle
import pandas as pd

with open("model/model_metadata.json") as f:
    meta = json.load(f)
species_order = meta["input_species_order_215"]

with open("model/IBD_vs_HC_best_model.pkl", "rb") as f:
    stage1_model = pickle.load(f)
with open("model/CD_vs_UC_best_model.pkl", "rb") as f:
    stage2_model = pickle.load(f)

# Load a sample matrix aligned to the exact 215 species relative abundance columns (%)
df = pd.read_excel("datasets/External_HMP2_124_species_relative_abundance.xlsx")
X = df.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
X.index = [str(s).split("s__")[-1].strip() for s in df.iloc[1:, 0]]
X_aligned = X.T.reindex(columns=species_order, fill_value=0.0).values

p_ibd = stage1_model.predict_proba(X_aligned)[:, 1]  # P(IBD | species profile)
p_cd  = stage2_model.predict_proba(X_aligned)[:, 1]  # P(CD | confirmed IBD profile)
```
