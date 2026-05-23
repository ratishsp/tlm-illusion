# The Illusion of Generalization in Tabular Language Models

Code and artifacts for the paper **["The Illusion of Generalization in Tabular Language Models"](https://arxiv.org/abs/2602.04031)** (ICML 2026).

We systematically re-evaluate **[Tabula-8B](https://github.com/mlfoundations/rtfm)** (Gardner et al.) as a representative Tabular Language Model (TLM) on 165 datasets from the UniPredict benchmark, and show that its reported gains likely do not reflect genuine tabular generalization.

## Repository layout

| Path | Role |
|------|------|
| `src/tlm_illusion/data` | `parse_traces` (Tabula-8B traces → prompt JSONL); `build_instruction_data` (Alpaca / Alpaca+Q training data) |
| `src/tlm_illusion/inference` | `run` — Llama-3-8B (+ optional LoRA adapter) over evaluation prompts |
| `src/tlm_illusion/metrics` | `score_predictions`, `collect_log_metrics`, `add_quartile_training_column`, `analyze_results` (lift over majority baseline, Cohen's κ, per-task-type) |
| `src/tlm_illusion/contamination` | `search_t4`, `filter_matches`, `verify` — find and confirm T4 evaluation leakage |
| `configs/` | torchtune LoRA recipe for the Alpaca / Alpaca+Q controls (paths templated) |
| `scripts/` | Cluster job-submission examples |
| `artifacts/` | Per-dataset metrics table |

Fine-tuning the controls uses torchtune directly:

```bash
tune run lora_finetune_single_device --config configs/lora_alpaca.yaml
```

## Setup

```bash
pip install -e .          # add ".[viz]" for the analyze_results figures
```

This installs the `tlm_illusion` package so the modules run as `python -m tlm_illusion.<module>`.

The fine-tuned LoRA adapters are on HuggingFace at
[`ratishsp/tlm-illusion-adapters`](https://huggingface.co/ratishsp/tlm-illusion-adapters);
pass a subfolder to `inference/run.py` via `--peft-path`.

## Quickstart

The evaluation pipeline runs end to end as:

```bash
# 1. Parse Tabula-8B inference traces into Alpaca-format prompts
python -m tlm_illusion.data.parse_traces --input-dir traces/ --output-dir prompts/

# 2. Run a model over a prompts file (omit --peft-path for the base model)
python -m tlm_illusion.inference.run \
    --prompts-file prompts/<dataset>.processed.jsonl \
    --output-file preds/<dataset>.jsonl \
    --peft-path <adapter-dir>

# 3. Score the predictions (accuracy for the model and for Tabula-8B)
python -m tlm_illusion.metrics.score_predictions preds/<dataset>.jsonl

# 4. Analyze lift over the majority baseline across all datasets
python -m tlm_illusion.metrics.analyze_results artifacts/per_dataset_metrics.csv
```

## Citation

```bibtex
@inproceedings{tlm-illusion-2026,
  title     = {The Illusion of Generalization in Tabular Language Models},
  author    = {Gorla, Aditya and Puduppully, Ratish},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2602.04031},
  archivePrefix = {arXiv}
}
```
