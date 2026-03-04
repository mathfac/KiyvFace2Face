"""
Prepare and format datasets for code agent LoRA/SFT training.

Supports:
  - CodeAlpaca-20k  (instruction-following code)
  - Evol-Instruct-Code (complex multi-step code)
  - Custom JSONL files

Output format (mlx-lm instruct format):
  {"messages": [
      {"role": "user",    "content": "<instruction>"},
      {"role": "assistant","content": "<code_response>"}
  ]}
"""

import json
import os
import random
from pathlib import Path
from typing import Optional

import click
from datasets import load_dataset
from rich.console import Console
from rich.progress import track

console = Console()

# ---------------------------------------------------------------------------
# System prompt used for all samples
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an expert programming assistant. "
    "Write clean, correct, and well-commented code. "
    "When asked to solve a problem, think step by step and provide a complete solution."
)


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------

def format_as_instruct(instruction: str, output: str, system: str = SYSTEM_PROMPT) -> dict:
    """Convert a single instruction/output pair to mlx-lm chat format."""
    return {
        "messages": [
            {"role": "system",    "content": system},
            {"role": "user",      "content": instruction.strip()},
            {"role": "assistant", "content": output.strip()},
        ]
    }


def format_code_alpaca(example: dict) -> Optional[dict]:
    """Map a CodeAlpaca record to the training format."""
    instruction = example.get("instruction", "").strip()
    inp = example.get("input", "").strip()
    output = example.get("output", "").strip()

    if not instruction or not output:
        return None

    if inp:
        prompt = f"{instruction}\n\n```\n{inp}\n```"
    else:
        prompt = instruction

    return format_as_instruct(prompt, output)


def format_evol_instruct(example: dict) -> Optional[dict]:
    """Map an Evol-Instruct record to the training format."""
    instruction = example.get("instruction", "").strip()
    output = example.get("output", "").strip()
    if not instruction or not output:
        return None
    return format_as_instruct(instruction, output)


def format_custom(example: dict) -> Optional[dict]:
    """
    Map a custom JSONL record. Accepts several common schema shapes:
      - {"instruction": ..., "output": ...}
      - {"prompt": ..., "completion": ...}
      - {"messages": [...]}  (pass-through if already formatted)
      - {"input": ..., "target": ...}
    """
    if "messages" in example:
        return example  # already in target format

    instruction = (
        example.get("instruction")
        or example.get("prompt")
        or example.get("input")
    )
    output = (
        example.get("output")
        or example.get("completion")
        or example.get("target")
        or example.get("response")
    )

    if not instruction or not output:
        return None
    return format_as_instruct(str(instruction), str(output))


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_code_alpaca(split_ratio: float = 0.95) -> tuple[list, list]:
    """Download and prepare CodeAlpaca-20k."""
    console.print("[bold cyan]Loading CodeAlpaca-20k...[/bold cyan]")
    ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    samples = []
    for ex in track(ds, description="Formatting CodeAlpaca"):
        rec = format_code_alpaca(ex)
        if rec:
            samples.append(rec)

    console.print(f"  Loaded {len(samples)} samples after filtering.")
    return _split(samples, split_ratio)


def load_evol_instruct(split_ratio: float = 0.95) -> tuple[list, list]:
    """Download and prepare Evol-Instruct-Code-80k."""
    console.print("[bold cyan]Loading Evol-Instruct-Code-80k...[/bold cyan]")
    ds = load_dataset("theblackcat102/evol-codealpaca-v1", split="train")
    samples = []
    for ex in track(ds, description="Formatting Evol-Instruct"):
        rec = format_evol_instruct(ex)
        if rec:
            samples.append(rec)

    console.print(f"  Loaded {len(samples)} samples after filtering.")
    return _split(samples, split_ratio)


def load_custom_jsonl(path: str, split_ratio: float = 0.95) -> tuple[list, list]:
    """Load a custom JSONL file."""
    console.print(f"[bold cyan]Loading custom dataset from {path}...[/bold cyan]")
    samples = []
    with open(path) as f:
        for line in track(f.readlines(), description="Formatting custom data"):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            rec = format_custom(ex)
            if rec:
                samples.append(rec)

    console.print(f"  Loaded {len(samples)} samples after filtering.")
    return _split(samples, split_ratio)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _split(samples: list, ratio: float) -> tuple[list, list]:
    random.shuffle(samples)
    n = int(len(samples) * ratio)
    return samples[:n], samples[n:]


def write_jsonl(records: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    console.print(f"  Wrote {len(records)} records -> [green]{path}[/green]")


def token_length_stats(records: list, tokenizer=None) -> None:
    """Print rough length statistics (character-based if no tokenizer)."""
    lengths = []
    for rec in records:
        text = " ".join(m["content"] for m in rec["messages"])
        lengths.append(len(text.split()))  # word-count proxy
    lengths.sort()
    n = len(lengths)
    console.print(
        f"  Length stats (words): "
        f"min={lengths[0]}  median={lengths[n//2]}  "
        f"p95={lengths[int(n*0.95)]}  max={lengths[-1]}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.option(
    "--dataset", "-d",
    type=click.Choice(["code_alpaca", "evol_instruct", "custom", "combined"]),
    default="code_alpaca",
    show_default=True,
    help="Which dataset to prepare.",
)
@click.option(
    "--custom-path", "-c",
    default=None,
    help="Path to custom JSONL file (required when --dataset=custom).",
)
@click.option(
    "--output-dir", "-o",
    default="./data/processed",
    show_default=True,
    help="Output directory for processed train/valid JSONL files.",
)
@click.option(
    "--max-samples", "-n",
    default=0,
    type=int,
    help="Cap dataset size (0 = use all).",
)
@click.option(
    "--split-ratio",
    default=0.95,
    show_default=True,
    help="Fraction of data used for training (rest is validation).",
)
@click.option(
    "--seed",
    default=42,
    show_default=True,
    help="Random seed for reproducibility.",
)
def main(dataset, custom_path, output_dir, max_samples, split_ratio, seed):
    """Prepare training data for local code agent fine-tuning."""
    random.seed(seed)
    out = Path(output_dir)

    if dataset == "code_alpaca":
        train, valid = load_code_alpaca(split_ratio)
    elif dataset == "evol_instruct":
        train, valid = load_evol_instruct(split_ratio)
    elif dataset == "custom":
        if not custom_path:
            raise click.UsageError("--custom-path is required for --dataset=custom")
        train, valid = load_custom_jsonl(custom_path, split_ratio)
    elif dataset == "combined":
        t1, v1 = load_code_alpaca(split_ratio)
        t2, v2 = load_evol_instruct(split_ratio)
        train = t1 + t2
        valid = v1 + v2
        random.shuffle(train)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if max_samples > 0:
        train = train[:max_samples]
        valid = valid[: max(1, int(max_samples * (1 - split_ratio)))]

    console.print(f"\n[bold]Dataset summary[/bold]")
    console.print(f"  Train samples : {len(train)}")
    console.print(f"  Valid samples : {len(valid)}")
    token_length_stats(train)

    write_jsonl(train, out / "train.jsonl")
    write_jsonl(valid, out / "valid.jsonl")
    console.print("\n[bold green]Done![/bold green]")


if __name__ == "__main__":
    main()
