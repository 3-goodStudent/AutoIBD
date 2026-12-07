#!/usr/bin/env bash
# ==============================================================================
# AutoIBD Upstream Shotgun Metagenomic Preprocessing Pipeline (bioBakery v3.1)
#
# Reproduces the raw-read quality control, host decontamination, taxonomic
# profiling, and functional pathway profiling described in Materials and Methods:
#   1. Trimmomatic v0.39 (paired-end adapter/quality trimming: Q20, MINLEN:50)
#   2. KneadData v0.12.0 (Bowtie2 host removal vs. hg37dec_v0.1; exclude <1M pairs)
#   3. MetaPhlAn 4 v4.0.6 (mpa_vJan21_CHOCOPhlAnSGB_202103, species rel. abundance)
#   4. HUMAnN 3 v3.6 (MetaCyc pathway profiling + relab normalization)
#
# Usage:
#   bash scripts/00_biobakery_preprocessing.sh \
#     --fastq-dir /path/to/ena_fastq \
#     --out-dir /path/to/biobakery_out \
#     --kneaddata-db /path/to/hg37dec_v0.1 \
#     --metaphlan-db /path/to/metaphlan4_db \
#     --threads 16
# ==============================================================================

set -euo pipefail

FASTQ_DIR=""
OUT_DIR=""
KNEADDATA_DB=""
METAPHLAN_DB=""
THREADS=8
MIN_READ_PAIRS=1000000
TRIMMOMATIC_JAR="${TRIMMOMATIC_JAR:-trimmomatic}"
MPA_INDEX="mpa_vJan21_CHOCOPhlAnSGB_202103"

usage() {
  cat <<'EOF'
Usage: 00_biobakery_preprocessing.sh [OPTIONS]

Required options:
  --fastq-dir DIR       Directory containing paired-end FASTQ files (*_1.fastq.gz, *_2.fastq.gz)
  --out-dir DIR         Output directory for QC, MetaPhlAn 4, and HUMAnN 3 profiles
  --kneaddata-db DIR    Path to KneadData human reference database (hg37dec_v0.1)
  --metaphlan-db DIR    Path to MetaPhlAn 4 database containing mpa_vJan21_CHOCOPhlAnSGB_202103

Optional:
  --threads INT         CPU threads per sample (default: 8)
  --min-pairs INT       Minimum paired reads retained post-QC (default: 1000000)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fastq-dir)    FASTQ_DIR="$2"; shift 2 ;;
    --out-dir)      OUT_DIR="$2"; shift 2 ;;
    --kneaddata-db) KNEADDATA_DB="$2"; shift 2 ;;
    --metaphlan-db) METAPHLAN_DB="$2"; shift 2 ;;
    --threads)      THREADS="$2"; shift 2 ;;
    --min-pairs)    MIN_READ_PAIRS="$2"; shift 2 ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${FASTQ_DIR}" || -z "${OUT_DIR}" || -z "${KNEADDATA_DB}" || -z "${METAPHLAN_DB}" ]]; then
  echo "Error: --fastq-dir, --out-dir, --kneaddata-db, and --metaphlan-db are required." >&2
  usage
  exit 1
fi

for cmd in kneaddata metaphlan merge_metaphlan_tables.py humann humann_renorm_table humann_join_tables; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: required bioBakery tool not found on PATH: $cmd" >&2
    exit 1
  fi
done

mkdir -p "${OUT_DIR}"/{01_kneaddata,02_metaphlan4,03_humann3,04_merged}
QC_LOG="${OUT_DIR}/04_merged/qc_read_counts.tsv"
echo -e "SampleID\tPostQC_PairedReads\tStatus" > "${QC_LOG}"

shopt -s nullglob
R1_FILES=("${FASTQ_DIR}"/*_1.fastq.gz)
if [[ ${#R1_FILES[@]} -eq 0 ]]; then
  echo "Error: No *_1.fastq.gz files found in ${FASTQ_DIR}" >&2
  exit 1
fi

for R1 in "${R1_FILES[@]}"; do
  SAMPLE="$(basename "${R1}" _1.fastq.gz)"
  R2="${FASTQ_DIR}/${SAMPLE}_2.fastq.gz"
  if [[ ! -f "${R2}" ]]; then
    echo "[WARN] Missing mate file ${R2}; skipping ${SAMPLE}." >&2
    continue
  fi

  echo "=== [${SAMPLE}] Step 1–2: Trimmomatic v0.39 + KneadData v0.12.0 (hg37dec_v0.1) ==="
  KD_DIR="${OUT_DIR}/01_kneaddata/${SAMPLE}"
  mkdir -p "${KD_DIR}"
  kneaddata \
    --input1 "${R1}" \
    --input2 "${R2}" \
    --reference-db "${KNEADDATA_DB}" \
    --output "${KD_DIR}" \
    --output-prefix "${SAMPLE}" \
    --threads "${THREADS}" \
    --trimmomatic-options "SLIDINGWINDOW:4:20 MINLEN:50" \
    --bypass-trf

  CLEAN_R1="${KD_DIR}/${SAMPLE}_paired_1.fastq"
  CLEAN_R2="${KD_DIR}/${SAMPLE}_paired_2.fastq"
  N_LINES="$(wc -l < "${CLEAN_R1}")"
  N_PAIRS=$(( N_LINES / 4 ))

  if (( N_PAIRS < MIN_READ_PAIRS )); then
    echo -e "${SAMPLE}\t${N_PAIRS}\tEXCLUDED_LOW_DEPTH" >> "${QC_LOG}"
    echo "[QC] Excluding ${SAMPLE}: ${N_PAIRS} paired reads (< ${MIN_READ_PAIRS})."
    continue
  fi
  echo -e "${SAMPLE}\t${N_PAIRS}\tPASS" >> "${QC_LOG}"

  MERGED_FQ="${KD_DIR}/${SAMPLE}_clean_merged.fastq"
  cat "${CLEAN_R1}" "${CLEAN_R2}" > "${MERGED_FQ}"

  echo "=== [${SAMPLE}] Step 3: MetaPhlAn 4 v4.0.6 (${MPA_INDEX}) ==="
  MPA_OUT="${OUT_DIR}/02_metaphlan4/${SAMPLE}_profile.tsv"
  metaphlan "${MERGED_FQ}" \
    --input_type fastq \
    --bowtie2db "${METAPHLAN_DB}" \
    --index "${MPA_INDEX}" \
    --bowtie2out "${OUT_DIR}/02_metaphlan4/${SAMPLE}.bowtie2.bz2" \
    --nproc "${THREADS}" \
    -t rel_ab \
    -o "${MPA_OUT}"

  echo "=== [${SAMPLE}] Step 4: HUMAnN 3 v3.6 MetaCyc Pathway Profiling ==="
  HUM_DIR="${OUT_DIR}/03_humann3/${SAMPLE}"
  mkdir -p "${HUM_DIR}"
  humann \
    --input "${MERGED_FQ}" \
    --output "${HUM_DIR}" \
    --taxonomic-profile "${MPA_OUT}" \
    --threads "${THREADS}"

  humann_renorm_table \
    --input "${HUM_DIR}/${SAMPLE}_clean_merged_pathabundance.tsv" \
    --output "${HUM_DIR}/${SAMPLE}_pathabundance_relab.tsv" \
    --units relab

  rm -f "${MERGED_FQ}"
done

echo "=== Merging per-sample MetaPhlAn 4 & HUMAnN 3 tables ==="
merge_metaphlan_tables.py "${OUT_DIR}"/02_metaphlan4/*_profile.tsv \
  > "${OUT_DIR}/04_merged/merged_metaphlan4_species_relab.tsv"

humann_join_tables \
  --input "${OUT_DIR}/03_humann3" \
  --file_name pathabundance_relab \
  --search-subdirectories \
  --output "${OUT_DIR}/04_merged/merged_humann3_pathabundance_relab.tsv"

echo "Done! Merged profiles written to ${OUT_DIR}/04_merged/"
