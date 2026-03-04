"""
Evaluate a fine-tuned code model on a held-out validation set.

Metrics computed:
  - Perplexity (next-token prediction loss)
  - Pass@1 on a small HumanEval-style benchmark (optional)
  - BLEU score against reference solutions (optional)

Usage:
    # Evaluate LoRA adapter (MLX)
    python scripts/evaluate.py \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter ./outputs/qwen2.5-coder-1.5b-lora/adapters \
        --data ./data/processed/valid.jsonl

    # Evaluate fused / standalone model
    python scripts/evaluate.py \
        --model ./outputs/qwen2.5-coder-1.5b-fused \
        --data ./data/processed/valid.jsonl
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()
ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Perplexity via mlx_lm
# ---------------------------------------------------------------------------

def eval_perplexity_mlx(model: str, adapter: str | None, data_file: str) -> float:
    """Run mlx_lm.lora in eval-only mode and parse the loss."""
    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model",       model,
        "--data",        str(Path(data_file).resolve()),
        "--val-batches", "50",
        "--iters",       "0",   # no training, just eval
    ]
    if adapter:
        cmd += ["--adapter-path", str(Path(adapter).resolve())]

    console.print("[cyan]Running perplexity evaluation (MLX)...[/cyan]")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)

    # Parse "Val loss X.XXXX" from stdout
    for line in result.stdout.splitlines():
        if "val loss" in line.lower():
            try:
                loss = float(line.split()[-1])
                return math.exp(loss)
            except ValueError:
                pass
    console.print("[yellow]Could not parse perplexity from output.[/yellow]")
    console.print(result.stdout[-2000:])
    return float("nan")


# ---------------------------------------------------------------------------
# Simple BLEU-based evaluation (pure Python)
# ---------------------------------------------------------------------------

def compute_bleu(predictions: list[str], references: list[str]) -> float:
    try:
        from sacrebleu.metrics import BLEU
        bleu = BLEU(effective_order=True)
        score = bleu.corpus_score(predictions, [references])
        return score.score
    except ImportError:
        console.print("[yellow]sacrebleu not installed; skipping BLEU.[/yellow]")
        return float("nan")


# ---------------------------------------------------------------------------
# HumanEval-lite: generate & execute code
# ---------------------------------------------------------------------------

HUMANEVAL_LITE = [
    {
        "task_id": "sum_list",
        "prompt": "Write a Python function `sum_list(lst)` that returns the sum of all numbers in a list.",
        "test": "assert sum_list([1,2,3]) == 6\nassert sum_list([]) == 0\nassert sum_list([-1, 1]) == 0",
        "reference": "def sum_list(lst):\n    return sum(lst)",
    },
    {
        "task_id": "reverse_string",
        "prompt": "Write a Python function `reverse_string(s)` that reverses a string.",
        "test": "assert reverse_string('hello') == 'olleh'\nassert reverse_string('') == ''",
        "reference": "def reverse_string(s):\n    return s[::-1]",
    },
    {
        "task_id": "fibonacci",
        "prompt": (
            "Write a Python function `fibonacci(n)` that returns the nth Fibonacci number "
            "(0-indexed: fibonacci(0)=0, fibonacci(1)=1, fibonacci(2)=1)."
        ),
        "test": "assert fibonacci(0)==0\nassert fibonacci(1)==1\nassert fibonacci(6)==8",
        "reference": "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a+b\n    return a",
    },
    {
        "task_id": "count_vowels",
        "prompt": "Write a Python function `count_vowels(s)` that counts the number of vowels in a string (case-insensitive).",
        "test": "assert count_vowels('Hello World') == 3\nassert count_vowels('xyz') == 0",
        "reference": "def count_vowels(s):\n    return sum(c.lower() in 'aeiou' for c in s)",
    },
]


def extract_code(text: str) -> str:
    """Extract the first Python code block from model output."""
    if "```python" in text:
        code = text.split("```python")[1].split("```")[0]
        return code.strip()
    if "```" in text:
        code = text.split("```")[1].split("```")[0]
        return code.strip()
    return text.strip()


def run_code_test(code: str, test: str) -> bool:
    """Execute code + test in a subprocess and return True if it passes."""
    full_code = code + "\n\n" + test
    try:
        result = subprocess.run(
            [sys.executable, "-c", full_code],
            capture_output=True, text=True, timeout=10
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def eval_humaneval_lite_mlx(model: str, adapter: str | None) -> dict:
    """Run the HumanEval-lite tasks using mlx_lm.generate."""
    try:
        from mlx_lm import load, generate
    except ImportError:
        console.print("[yellow]mlx_lm not installed; skipping HumanEval-lite.[/yellow]")
        return {}

    console.print("[cyan]Loading model for HumanEval-lite...[/cyan]")
    load_kwargs = {}
    if adapter:
        load_kwargs["adapter_path"] = adapter
    model_obj, tokenizer = load(model, **load_kwargs)

    results = {}
    passed = 0
    for task in HUMANEVAL_LITE:
        prompt = (
            f"Write Python code to solve the following task.\n\n"
            f"Task: {task['prompt']}\n\n"
            f"Provide only the function definition in a Python code block."
        )
        messages = [{"role": "user", "content": prompt}]
        chat_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        response = generate(
            model_obj, tokenizer,
            prompt=chat_prompt,
            max_tokens=512,
            verbose=False,
        )
        code = extract_code(response)
        ok = run_code_test(code, task["test"])
        results[task["task_id"]] = {"passed": ok, "generated": code}
        if ok:
            passed += 1
        status = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
        console.print(f"  {task['task_id']:20s} {status}")

    results["pass_at_1"] = passed / len(HUMANEVAL_LITE)
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.option("--model",   "-m", required=True, help="Model name/path.")
@click.option("--adapter", "-a", default=None,  help="Path to LoRA adapter (optional).")
@click.option("--data",    "-d", required=True, help="JSONL validation file.")
@click.option(
    "--skip-ppl",   is_flag=True, default=False, help="Skip perplexity evaluation."
)
@click.option(
    "--humaneval",  is_flag=True, default=False, help="Run HumanEval-lite code execution tests."
)
@click.option(
    "--output-json", default=None, help="Write results to this JSON file."
)
def main(model, adapter, data, skip_ppl, humaneval, output_json):
    """Evaluate a fine-tuned code model."""
    results = {}

    if not skip_ppl:
        ppl = eval_perplexity_mlx(model, adapter, data)
        results["perplexity"] = ppl
        console.print(f"\n[bold]Perplexity:[/bold] {ppl:.3f}")

    if humaneval:
        he_results = eval_humaneval_lite_mlx(model, adapter)
        results["humaneval_lite"] = he_results
        if "pass_at_1" in he_results:
            console.print(f"\n[bold]HumanEval-lite Pass@1:[/bold] {he_results['pass_at_1']:.1%}")

    # Summary table
    table = Table(title="Evaluation Summary", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value",  style="green")
    for k, v in results.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:.4f}")
        elif isinstance(v, dict):
            table.add_row(k, str({kk: vv for kk, vv in v.items() if kk != "generated"}))
        else:
            table.add_row(k, str(v))
    console.print(table)

    if output_json:
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"Results written to [cyan]{output_json}[/cyan]")


if __name__ == "__main__":
    main()
