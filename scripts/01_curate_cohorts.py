"""Step 1: Cohort Curation, HMP2 Participant-Overlap Audit, and Table 1 Summary.

Reads the curated multi-cohort metadata workbook (`datasets/sample_metadata.xlsx`)
and species relative abundance matrices (`datasets/IBD_vs_HC_species_relative_abundance.xlsx`,
`datasets/External_HMP2_124_species_relative_abundance.xlsx`), verifies strict
sample-level and participant-level disjointness between the development cohort
(n = 1,086) and the unseen external HMP2 validation cohort (n = 124; 18 participants),
and writes `results/table1_summary_1086.csv`.

Optional `--audit-ena` queries the public ENA Portal REST API to verify BioProject
accession run membership online.
"""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import urllib.request

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "datasets"
RES_DIR = REPO_ROOT / "results"

BIOPROJECT_ORDER = [
    "PRJNA429990",
    "PRJEB15371",
    "PRJNA400072",
    "PRJNA398089",
    "PRJEB1220",
    "PRJNA389280",
]


def _fmt2(x: float) -> str:
    """Round half-up to 2 decimal places."""
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _summarize_t1_row(bp_id: str, sub: pd.DataFrame, n_orig: int) -> dict:
    """Format one Table 1 summary row with uniform 2-decimal rounding."""
    n = len(sub)
    vc = sub["Host_disease"].value_counts()
    hc, cd, uc = int(vc.get("HC", 0)), int(vc.get("CD", 0)), int(vc.get("UC", 0))
    ages = pd.to_numeric(sub["Age"], errors="coerce").dropna()
    bmis = pd.to_numeric(sub["BMI"], errors="coerce").dropna()
    sex_vc = sub["Sex"].dropna().astype(str).str.strip().str.lower().value_counts()
    m_cnt = int(sex_vc.get("male", 0) + sex_vc.get("m", 0))
    f_cnt = int(sex_vc.get("female", 0) + sex_vc.get("f", 0))
    c_vc = sub["Country"].value_counts()
    c_str = " / ".join(f"{k} ({_fmt2(v / n * 100)}%)" for k, v in c_vc.items()) if n else "NA"
    is_overall = bp_id == "Overall"
    return {
        "BioProjectID": bp_id,
        "Original_Samples": n_orig,
        "Retained_Samples": n,
        "HC_n_pct": f"{hc} ({_fmt2(hc / n * 100)}%)" if n else "0",
        "CD_n_pct": f"{cd} ({_fmt2(cd / n * 100)}%)" if n else "0",
        "UC_n_pct": f"{uc} ({_fmt2(uc / n * 100)}%)" if n else "0",
        "Age_Mean_SD": f"{_fmt2(ages.mean())} ± {_fmt2(ages.std())}{'ᵃ' if is_overall else ''}" if len(ages) else "NA",
        "BMI_Mean_SD": f"{_fmt2(bmis.mean())} ± {_fmt2(bmis.std())}{'ᵇ' if is_overall else ''}" if len(bmis) else "NA",
        "Sex_M_F": f"{m_cnt}/{f_cnt} ({_fmt2(m_cnt / f_cnt)}:1){'ᶜ' if is_overall else ''}" if (m_cnt + f_cnt) and f_cnt else "NA",
        "Country_Distribution": c_str,
    }


def audit_ena_accessions(meta_all: pd.DataFrame) -> None:
    """Optionally verify run accessions against the public ENA Portal REST API."""
    for bp in BIOPROJECT_ORDER:
        url = (
            "https://www.ebi.ac.uk/ena/portal/api/filereport?"
            f"accession={bp}&result=read_run&fields=run_accession,sample_accession&format=tsv"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "AutoIBD-Reproducibility/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()
        ena_runs = {ln.split("\t")[0].strip() for ln in lines[1:] if ln.strip()}
        cohort_runs = set(meta_all.loc[meta_all["BioProjectID"] == bp, "SampleID"].astype(str).str.strip())
        matched = len(cohort_runs & ena_runs)
        print(f"  [ENA Audit] {bp}: {matched}/{len(cohort_runs)} runs confirmed in ENA")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify cohort curation, zero HMP2 overlap, and build Table 1.")
    parser.add_argument("--audit-ena", action="store_true", help="Query ENA REST API to confirm run accessions online.")
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    meta_xlsx = DATA_DIR / "sample_metadata.xlsx"
    meta_dev = pd.read_excel(meta_xlsx, sheet_name="Development_1086")
    meta_ext = pd.read_excel(meta_xlsx, sheet_name="External_HMP2_124")

    meta_dev["SampleID"] = meta_dev["SampleID"].astype(str).str.strip()
    meta_ext["SampleID"] = meta_ext["SampleID"].astype(str).str.strip()

    # 1. Enforce exact cohort dimensions & strict participant/sample disjointness
    assert len(meta_dev) == 1086, f"Expected 1,086 development samples, got {len(meta_dev)}"
    assert len(meta_ext) == 124, f"Expected 124 external HMP2 samples, got {len(meta_ext)}"
    dev_vc = meta_dev["Host_disease"].value_counts().to_dict()
    ext_vc = meta_ext["Host_disease"].value_counts().to_dict()
    assert dev_vc == {"CD": 399, "UC": 348, "HC": 339}, f"Unexpected dev class counts: {dev_vc}"
    assert ext_vc == {"HC": 60, "UC": 39, "CD": 25}, f"Unexpected ext HMP2 class counts: {ext_vc}"
    assert meta_ext["subject_id"].nunique() == 18, f"Expected 18 held-out HMP2 subjects, got {meta_ext['subject_id'].nunique()}"
    assert set(meta_dev["SampleID"]).isdisjoint(set(meta_ext["SampleID"])), "Sample overlap detected!"
    assert set(meta_dev["subject_id"]).isdisjoint(set(meta_ext["subject_id"])), "Participant overlap detected!"

    # 2. Verify 1:1 SampleID alignment with species abundance workbooks
    sp_dev = pd.read_excel(DATA_DIR / "IBD_vs_HC_species_relative_abundance.xlsx")
    sp_ext = pd.read_excel(DATA_DIR / "External_HMP2_124_species_relative_abundance.xlsx")
    dev_cols = [str(c).strip() for c in sp_dev.columns[1:]]
    ext_cols = [str(c).strip() for c in sp_ext.columns[1:]]
    assert set(dev_cols) == set(meta_dev["SampleID"]), "Development SampleID mismatch vs species abundance matrix!"
    assert set(ext_cols) == set(meta_ext["SampleID"]), "External HMP2 SampleID mismatch vs species abundance matrix!"
    assert len(sp_dev) - 1 == 215, f"Expected 215 prevalent species, got {len(sp_dev) - 1}"

    # 3. Recompute Table 1 summary across the 6 BioProjects + Overall + External_HMP2
    meta_all = pd.concat([meta_dev, meta_ext], ignore_index=True)
    t1_rows = []
    for bp in BIOPROJECT_ORDER + ["Overall"]:
        sub = meta_dev if bp == "Overall" else meta_dev[meta_dev["BioProjectID"] == bp]
        n_orig = len(meta_all) if bp == "Overall" else int((meta_all["BioProjectID"] == bp).sum())
        t1_rows.append(_summarize_t1_row(bp, sub, n_orig))
    t1_rows.append(_summarize_t1_row("External_HMP2", meta_ext, len(meta_ext)))

    out_csv = RES_DIR / "table1_summary_1086.csv"
    pd.DataFrame(t1_rows).to_csv(out_csv, index=False)

    print(f"Verified Development cohort: n={len(meta_dev)} ({dev_vc}) | 215 prevalent species")
    print(f"Verified External HMP2 cohort: n={len(meta_ext)} ({ext_vc}, {meta_ext['subject_id'].nunique()} subjects) | 0 overlap")
    print(f"Wrote Table 1 summary -> {out_csv}")

    if args.audit_ena:
        audit_ena_accessions(meta_all)


if __name__ == "__main__":
    main()
