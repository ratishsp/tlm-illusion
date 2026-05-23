#!/bin/bash
# Submit a T4 search job for each zip listed in zip_list.txt, spacing out
# submissions to avoid hammering the HuggingFace download endpoint.
#
# Usage: ./scripts/submit_search_sweep.sh [search-terms-file]
#   reads zip archive names (one per line) from zip_list.txt
#   DELAY (seconds between submissions) defaults to 900

set -euo pipefail

SEARCH_FILE=${1:-search_terms.txt}
DELAY=${DELAY:-900}

while read -r zip; do
    [ -z "$zip" ] && continue
    echo "$(date '+%Y-%m-%d %H:%M:%S') - submitting search for $zip"
    sbatch scripts/search_t4.sh "$zip" "$SEARCH_FILE"
    echo "$(date '+%Y-%m-%d %H:%M:%S') - sleeping ${DELAY}s before next submission..."
    sleep "$DELAY"
done < zip_list.txt
