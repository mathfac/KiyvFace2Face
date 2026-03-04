"""
Fuse a trained LoRA adapter into the base model weights.

After fusion you get a single standalone model that can be used for inference
without the PEFT/MLX adapter machinery.

Usage:
    python scripts/fuse_adapter.py \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter ./outputs/qwen2.5-coder-1.5b-lora/adapters \
        --output  ./outputs/qwen2.5-coder-1.5b-fused
"""

import subprocess
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel

console = Console()
ROOT = Path(__file__).parent.parent


@click.command()
@click.option("--model",   "-m", required=True, help="Base model name or HuggingFace ID.")
@click.option("--adapter", "-a", required=True, help="Path to saved LoRA adapters directory.")
@click.option("--output",  "-o", required=True, help="Output directory for the fused model.")
@click.option(
    "--backend",
    type=click.Choice(["mlx", "torch"]),
    default="mlx",
    show_default=True,
)
@click.option(
    "--upload-repo", "-u",
    default=None,
    help="Optional: upload fused model to this HuggingFace repo ID.",
)
def main(model, adapter, output, backend, upload_repo):
    """Merge LoRA adapter weights into the base model."""
    out_path = Path(output)
    out_path.mkdir(parents=True, exist_ok=True)

    if backend == "mlx":
        cmd = [
            sys.executable, "-m", "mlx_lm.fuse",
            "--model",        model,
            "--adapter-path", str(Path(adapter).resolve()),
            "--save-path",    str(out_path.resolve()),
        ]
        if upload_repo:
            cmd += ["--upload-repo", upload_repo]

        console.print(Panel(" ".join(cmd), title="Fuse Command", border_style="blue"))
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            console.print("[bold red]Fusion failed.[/bold red]")
            sys.exit(result.returncode)

    else:
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
        except ImportError as e:
            console.print(f"[red]Missing dependency: {e}[/red]")
            sys.exit(1)

        console.print(f"[cyan]Loading base model {model}...[/cyan]")
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            model, trust_remote_code=True, torch_dtype=torch.float16
        )
        console.print(f"[cyan]Loading adapter from {adapter}...[/cyan]")
        peft_model = PeftModel.from_pretrained(base, adapter)
        console.print("[cyan]Merging weights...[/cyan]")
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(out_path))
        tokenizer.save_pretrained(str(out_path))

        if upload_repo:
            console.print(f"[cyan]Uploading to {upload_repo}...[/cyan]")
            merged.push_to_hub(upload_repo)
            tokenizer.push_to_hub(upload_repo)

    console.print(f"\n[bold green]Fused model saved to: {out_path}[/bold green]")
    console.print("\nRun inference:")
    console.print(f"  python scripts/inference.py --model {out_path}")


if __name__ == "__main__":
    main()
