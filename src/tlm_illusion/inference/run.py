"""Run Llama-3-8B (optionally with a LoRA adapter) over evaluation prompts.

Reads a JSONL file of prompts, greedily decodes a prediction for each, and
writes a JSONL file with the model prediction alongside the reference label and
the original Tabula-8B prediction for comparison.

A single generation budget (``--max-new-tokens``, default 128) is used for all
task types.
Score the output with ``tlm_illusion.metrics.score_predictions``.
"""

from __future__ import annotations

import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "meta-llama/Meta-Llama-3-8B"
DEFAULT_MAX_NEW_TOKENS = 128


def load_model(model_id: str, peft_path: str | None):
    """Load the base causal LM and, if given, wrap it with a LoRA adapter."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", torch_dtype=torch.float16
    )
    if peft_path:
        model = PeftModel.from_pretrained(model, peft_path)
    return tokenizer, model


def generate_predictions(
    prompts_file: str,
    output_file: str,
    tokenizer,
    model,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    log_every: int = 50,
) -> None:
    """Greedily decode a prediction for every prompt and stream results to disk."""
    with open(prompts_file, encoding="utf-8") as f_in, open(output_file, "w", encoding="utf-8") as f_out:
        for i, line in enumerate(f_in, start=1):
            prompt = json.loads(line)
            inputs = tokenizer(prompt["alpaca_prompt"], return_tensors="pt").to("cuda")

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            generated = outputs[0][inputs["input_ids"].shape[-1]:]
            text = tokenizer.decode(generated, skip_special_tokens=True).strip().split("\n")[0]

            f_out.write(json.dumps({
                "prompt": prompt["alpaca_prompt"],
                "alpaca_prediction": text,
                "tabula_prediction": prompt["tabula_prediction"],
                "label": prompt["label"],
            }) + "\n")
            f_out.flush()

            if i % log_every == 0:
                print(i)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference over a JSONL prompts file.")
    parser.add_argument("--prompts-file", required=True, help="Input prompts JSONL.")
    parser.add_argument("--output-file", required=True, help="Output predictions JSONL.")
    parser.add_argument("--peft-path", default=None, help="LoRA adapter dir (omit for base model).")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base model id.")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Generation budget.")
    args = parser.parse_args()

    tokenizer, model = load_model(args.model_id, args.peft_path)
    generate_predictions(args.prompts_file, args.output_file, tokenizer, model, args.max_new_tokens)


if __name__ == "__main__":
    main()
