"""Search the T4 training corpus for evaluation examples (contamination probe).

Downloads a single T4 zip archive from the ``mlfoundations/t4-full`` HuggingFace
dataset, extracts it, and scans every parquet row for any of the search terms.
Matching rows are appended to a CSV (``zip_file,parquet_file,row``).

Matching options:
  * substring (default) or whole-word (``--word-boundary``) matching;
  * an optional context filter (``--context-terms`` / ``--context-file``) with
    ``--strict``, which only keeps a row if it also contains a context term.
    This reduces false positives for short/ambiguous search terms (e.g. requiring
    Pokemon-specific columns like "type 1", "hp", "attack" when matching names).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "mlfoundations/t4-full"
PROGRESS_EVERY = 1000


def read_terms(inline: list[str] | None, term_file: str | None) -> list[str]:
    """Collect search terms from inline args and/or a file (one per line)."""
    terms: list[str] = list(inline or [])
    if term_file:
        terms += [ln.strip() for ln in Path(term_file).read_text().splitlines() if ln.strip()]
    return terms


def make_matcher(terms: list[str], word_boundary: bool, context: list[str], strict: bool):
    """Return a predicate ``row_str -> bool`` for the chosen matching strategy."""
    lowered = [t.lower() for t in terms]
    context_lower = [c.lower() for c in context]
    patterns = [re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE) for t in terms] if word_boundary else None

    def has_term(row_str: str, row_lower: str) -> bool:
        if word_boundary:
            return any(p.search(row_str) for p in patterns)
        return any(t in row_lower for t in lowered)

    def matches(row_str: str) -> bool:
        row_lower = row_str.lower()
        if not has_term(row_str, row_lower):
            return False
        if strict and context_lower:
            return any(c in row_lower for c in context_lower)
        return True

    return matches


def scan_zip(zip_name: str, matcher, output_file: str, parquet_filter: str | None, start: float) -> int:
    """Download, extract, and scan one T4 zip; append matches. Returns match count."""
    zip_path = hf_hub_download(repo_id=REPO_ID, filename=zip_name, repo_type="dataset")
    extract_dir = f"temp_{zip_name.replace('.zip', '')}"
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    match_count = 0
    try:
        for root, _, files in os.walk(extract_dir):
            for index, file in enumerate(files):
                if not file.endswith(".parquet"):
                    continue
                if parquet_filter and file != parquet_filter:
                    continue
                parquet_path = os.path.join(root, file)
                try:
                    df = pd.read_parquet(parquet_path)
                    matches = df[df.apply(lambda row: matcher(str(row.to_dict())), axis=1)]
                    if not matches.empty:
                        match_count += len(matches)
                        with open(output_file, "a") as f:
                            for _, row in matches.iterrows():
                                print(f"MATCH: {file}")
                                f.write(f"{zip_name},{file},{row.to_dict()}\n")
                except Exception as e:  # keep scanning even if one parquet is unreadable
                    print(f"Error reading {parquet_path}: {e}")
                if index % PROGRESS_EVERY == 0:
                    print(f"{index} parquets, {match_count} matches, {time.time() - start:.1f}s")
    finally:
        shutil.rmtree(extract_dir, ignore_errors=True)
        if os.path.exists(zip_path):
            os.remove(zip_path)
    return match_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the T4 corpus for contamination.")
    parser.add_argument("--zip-file", required=True, help="T4 zip archive to scan (e.g. chunk-0098.zip).")
    parser.add_argument("--search-strings", nargs="*", help="Inline search terms.")
    parser.add_argument("--search-file", help="File of search terms, one per line.")
    parser.add_argument("--output-file", default="matches.csv", help="CSV to append matches to.")
    parser.add_argument("--word-boundary", action="store_true", help="Whole-word matching.")
    parser.add_argument("--strict", action="store_true", help="Require a context term to be present.")
    parser.add_argument("--context-terms", nargs="*", default=[], help="Context terms for --strict.")
    parser.add_argument("--context-file", help="File of context terms, one per line.")
    parser.add_argument("--parquet-file", help="Only scan this parquet filename within the zip.")
    args = parser.parse_args()

    terms = read_terms(args.search_strings, args.search_file)
    if not terms:
        parser.error("No search terms; pass --search-strings and/or --search-file.")
    context = read_terms(args.context_terms, args.context_file)

    print(f"Searching {len(terms)} terms | word_boundary={args.word_boundary} | "
          f"strict={args.strict} | parquet={args.parquet_file or 'all'}")

    if not os.path.exists(args.output_file):
        with open(args.output_file, "w") as f:
            f.write("zip_file,parquet_file,row\n")

    matcher = make_matcher(terms, args.word_boundary, context, args.strict)
    start = time.time()
    total = scan_zip(args.zip_file, matcher, args.output_file, args.parquet_file, start)
    print(f"\nDone. {total} matches saved to {args.output_file}")


if __name__ == "__main__":
    main()
