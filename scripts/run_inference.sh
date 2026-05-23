#!/bin/bash
# Run inference over a prompts JSONL, optionally with a LoRA adapter.
#
# The "PROMPTS_FILE=" line below is parsed by
# tlm_illusion.metrics.collect_log_metrics, so keep it when capturing logs:
#   bash scripts/run_inference.sh --prompts-file ... --output-file ... > output_<dataset>.log
#
# Adapt the environment setup to your cluster (pick one):
#   module load python3/3.10.12 cuda/12.8.0 && source ~/envs/<env>/bin/activate
#   source ~/miniconda3/etc/profile.d/conda.sh && conda activate <env>

set -euo pipefail

PEFT_PATH=""
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --prompts-file) PROMPTS_FILE="$2"; shift ;;
        --output-file) OUTPUT_FILE="$2"; shift ;;
        --peft-path) PEFT_PATH="$2"; shift ;;
        --help) echo "Usage: $0 --prompts-file <file> --output-file <file> [--peft-path <dir>]"; exit 0 ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

if [[ -z "${PROMPTS_FILE:-}" || -z "${OUTPUT_FILE:-}" ]]; then
    echo "Usage: $0 --prompts-file <file> --output-file <file> [--peft-path <dir>]"
    exit 1
fi

echo "PROMPTS_FILE=$PROMPTS_FILE"
echo "OUTPUT_FILE=$OUTPUT_FILE"
echo "PEFT_PATH=${PEFT_PATH:-<base model>}"

CMD=(python -m tlm_illusion.inference.run --prompts-file "$PROMPTS_FILE" --output-file "$OUTPUT_FILE")
[[ -n "$PEFT_PATH" ]] && CMD+=(--peft-path "$PEFT_PATH")
"${CMD[@]}"
