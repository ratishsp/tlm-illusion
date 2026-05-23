#!/bin/bash
# Fine-tune the Alpaca / Alpaca+Q LoRA control with torchtune.
#
# Example LSF batch header (edit queue/resources, or replace with #SBATCH for Slurm):
#BSUB -q <queue>
#BSUB -gpu "num=1"
#BSUB -n 4
#BSUB -R "rusage[mem=12000]"
#BSUB -R "span[hosts=1]"
#BSUB -W 16:00
#BSUB -o output_%J.log
#BSUB -e error_%J.log

set -euo pipefail

# Environment setup (edit for your cluster):
#   module load python3/3.10.12 cuda/12.8.0 && source ~/envs/<env>/bin/activate

# Build the dataset first (omit --tabular-dir for the plain Alpaca control):
#   python -m tlm_illusion.data.build_instruction_data \
#       --tabular-dir /path/to/processed --output /path/to/combined_dataset.jsonl
# then point dataset.data_files in configs/lora_alpaca.yaml at that file.

tune run lora_finetune_single_device --config configs/lora_alpaca.yaml
