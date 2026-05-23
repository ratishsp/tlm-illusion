#!/bin/sh
# Search one T4 zip archive for contamination (Slurm example).
#
# Usage: sbatch scripts/search_t4.sh <zip-file> [search-terms-file]
#   <zip-file>           a T4 archive name, e.g. chunk-0098.zip
#   [search-terms-file]  one search term per line (default: search_terms.txt)

#SBATCH --job-name=t4_search
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --time=4:00:00
#SBATCH --mem=8G

set -eu

# Environment setup (edit for your cluster):
#   source ~/miniconda3/etc/profile.d/conda.sh && conda activate <env>

ZIP_FILE=$1
SEARCH_FILE=${2:-search_terms.txt}

python -m tlm_illusion.contamination.search_t4 \
    --zip-file "$ZIP_FILE" \
    --search-file "$SEARCH_FILE" \
    --output-file "matches_${ZIP_FILE%.zip}.csv"
