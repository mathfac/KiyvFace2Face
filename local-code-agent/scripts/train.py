"""
Main training entry point for local code agent fine-tuning.

Supports two training paths:
  1. MLX-LM (default, recommended for Apple Silicon M4)
     - Uses mlx_lm.lora CLI under the hood
     - Fastest on Apple Silicon unified memory
  2. PyTorch + PEFT/LoRA (fallback, requires 'torch' extra)
     - Uses HuggingFace Trainer + PEFT
     - Works on any platform with MPS/CUDA/CPU

Usage:
    # LoRA fine-tuning with MLX (recommended)
    python scripts/train.py --config configs/lora_qwen2.5_1.5b.yaml

    # PyTorch path
    python scripts/train.py --config configs/lora_qwen2.5_1.5b.yaml --backend torch

    # Quick smoke-test with a tiny subset
    python scripts/train.py --config configs/lora_qwen2.5_1.5b.yaml --dry-run
"""

import subprocess
import sys
from pathlib import Path

import click
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def display_config(cfg: dict, config_path: str) -> None:
    table = Table(title=f"Training Config: {config_path}", show_header=True)
    table.add_column("Section", style="cyan")
    table.add_column("Key", style="white")
    table.add_column("Value", style="green")
    for section, values in cfg.items():
        if isinstance(values, dict):
            for k, v in values.items():
                table.add_row(section, k, str(v))
        else:
            table.add_row("", section, str(values))
    console.print(table)


# ---------------------------------------------------------------------------
# MLX-LM training path
# ---------------------------------------------------------------------------

def train_mlx(cfg: dict, dry_run: bool = False) -> None:
    """
    Invoke mlx_lm.lora as a subprocess.

    mlx_lm provides a high-level CLI that handles:
      - Model download from HuggingFace Hub
      - Model conversion to MLX format + optional quantization
      - LoRA adapter training
      - Checkpointing
    """
    model_name = cfg["model"]["name"]
    quantize   = cfg["model"].get("quantize")
    lora_cfg   = cfg.get("lora", {})
    train_cfg  = cfg["training"]
    data_cfg   = cfg["data"]

    output_dir = ROOT / train_cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build mlx_lm.lora command
    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model",       model_name,
        "--train",
        "--data",        str(ROOT / data_cfg["train_file"].lstrip("./")),
        "--val-batches", str(train_cfg.get("eval_steps", 25)),
        "--iters",       str(train_cfg["num_iters"]),
        "--batch-size",  str(train_cfg["batch_size"]),
        "--lora-layers", str(lora_cfg.get("rank", 16)),  # mlx uses num layers, not rank
        "--learning-rate", str(train_cfg["learning_rate"]),
        "--steps-per-report", str(cfg.get("logging", {}).get("log_every", 10)),
        "--steps-per-eval",   str(train_cfg.get("eval_every", 100)),
        "--save-every",       str(train_cfg.get("save_every", 200)),
        "--adapter-path",     str(output_dir / "adapters"),
        "--max-seq-length",   str(train_cfg["max_seq_length"]),
    ]

    if quantize:
        cmd += ["--q-bits", "4" if quantize == "4bit" else "8"]

    if train_cfg.get("grad_checkpoint", False):
        cmd += ["--grad-checkpoint"]

    if dry_run:
        cmd += ["--iters", "5", "--val-batches", "2"]
        console.print("[yellow]DRY RUN: limited to 5 iterations[/yellow]")

    console.print(Panel(" ".join(cmd), title="MLX-LM Command", border_style="blue"))

    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        console.print("[bold red]Training failed![/bold red]")
        sys.exit(result.returncode)

    console.print(f"\n[bold green]Training complete![/bold green]")
    console.print(f"Adapters saved to: [cyan]{output_dir / 'adapters'}[/cyan]")
    console.print("\nNext steps:")
    console.print("  Evaluate : python scripts/evaluate.py --adapter", output_dir / "adapters")
    console.print("  Fuse     : python scripts/fuse_adapter.py --adapter", output_dir / "adapters")
    console.print("  Chat     : python scripts/inference.py --adapter", output_dir / "adapters")


# ---------------------------------------------------------------------------
# PyTorch + PEFT training path
# ---------------------------------------------------------------------------

def train_torch(cfg: dict, dry_run: bool = False) -> None:
    """Full PyTorch training loop using HuggingFace Trainer + PEFT LoRA."""
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Trainer,
            TrainingArguments,
        )
        from datasets import load_dataset as hf_load_dataset
    except ImportError as e:
        console.print(f"[red]Missing dependency: {e}[/red]")
        console.print("Install with: pip install torch transformers peft accelerate")
        sys.exit(1)

    model_name = cfg["model"]["name"]
    lora_cfg   = cfg.get("lora", {})
    train_cfg  = cfg["training"]
    data_cfg   = cfg["data"]
    output_dir = ROOT / train_cfg["output_dir"]

    console.print(f"[cyan]Loading tokenizer & model: {model_name}[/cyan]")

    # Detect device
    if torch.backends.mps.is_available():
        device = "mps"
        console.print("[green]Using Apple Silicon MPS backend[/green]")
    elif torch.cuda.is_available():
        device = "cuda"
        console.print("[green]Using CUDA[/green]")
    else:
        device = "cpu"
        console.print("[yellow]Using CPU (slow)[/yellow]")

    # Load model
    load_kwargs: dict = {"device_map": "auto" if device != "mps" else None}
    quantize = cfg["model"].get("quantize")
    if quantize == "4bit":
        try:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            console.print("[cyan]4-bit quantization enabled (BitsAndBytes)[/cyan]")
        except ImportError:
            console.print("[yellow]bitsandbytes not found; loading in fp16[/yellow]")
            load_kwargs["torch_dtype"] = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, **load_kwargs
    )
    if device == "mps":
        model = model.to("mps")

    # Apply LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.get("rank", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Load & tokenize dataset
    max_len = train_cfg["max_seq_length"]

    def tokenize(example):
        msgs = example["messages"]
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        enc = tokenizer(text, truncation=True, max_length=max_len, padding=False)
        enc["labels"] = enc["input_ids"].copy()
        return enc

    raw_train = hf_load_dataset(
        "json",
        data_files=str(ROOT / data_cfg["train_file"].lstrip("./")),
        split="train",
    )
    raw_valid = hf_load_dataset(
        "json",
        data_files=str(ROOT / data_cfg["valid_file"].lstrip("./")),
        split="train",
    )

    if dry_run:
        raw_train = raw_train.select(range(min(20, len(raw_train))))
        raw_valid = raw_valid.select(range(min(4,  len(raw_valid))))

    tok_train = raw_train.map(tokenize, remove_columns=raw_train.column_names)
    tok_valid = raw_valid.map(tokenize, remove_columns=raw_valid.column_names)

    # Training arguments
    num_iters   = 10 if dry_run else train_cfg["num_iters"]
    batch_size  = train_cfg["batch_size"]
    grad_accum  = train_cfg.get("gradient_accumulation_steps", 8)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=num_iters,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg.get("lr_schedule", "cosine"),
        warmup_steps=train_cfg.get("warmup_steps", 50),
        save_steps=train_cfg.get("save_every", 200),
        eval_steps=train_cfg.get("eval_every", 100),
        eval_strategy="steps",
        logging_steps=cfg.get("logging", {}).get("log_every", 10),
        fp16=(device == "cuda"),
        gradient_checkpointing=train_cfg.get("grad_checkpoint", True),
        report_to="wandb" if cfg.get("logging", {}).get("use_wandb") else "none",
        remove_unused_columns=False,
        dataloader_num_workers=0,  # required for MPS
        use_mps_device=(device == "mps"),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_train,
        eval_dataset=tok_valid,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )

    console.print("[cyan]Starting PyTorch training...[/cyan]")
    trainer.train()

    # Save LoRA adapter
    adapter_path = output_dir / "adapters"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    console.print(f"\n[bold green]Training complete![/bold green]")
    console.print(f"LoRA adapter saved to: [cyan]{adapter_path}[/cyan]")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.option(
    "--config", "-c",
    required=True,
    help="Path to YAML training config (e.g. configs/lora_qwen2.5_1.5b.yaml).",
)
@click.option(
    "--backend", "-b",
    type=click.Choice(["mlx", "torch"]),
    default="mlx",
    show_default=True,
    help="Training backend. 'mlx' is recommended on Apple Silicon.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Run 5-10 iterations only to verify the setup works end-to-end.",
)
def main(config, backend, dry_run):
    """Fine-tune a code LLM using LoRA on Apple Silicon M4."""
    cfg = load_config(config)
    display_config(cfg, config)

    if dry_run:
        console.print(Panel("[yellow]DRY RUN MODE[/yellow]", border_style="yellow"))

    console.print(f"\n[bold]Backend:[/bold] {backend}")
    console.print(f"[bold]Model:[/bold]   {cfg['model']['name']}")
    console.print(f"[bold]Output:[/bold]  {cfg['training']['output_dir']}\n")

    if backend == "mlx":
        train_mlx(cfg, dry_run)
    else:
        train_torch(cfg, dry_run)


if __name__ == "__main__":
    main()
