"""
Interactive inference / chat with the fine-tuned code agent.

Usage:
    # Chat with base model + LoRA adapter (MLX)
    python scripts/inference.py \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter ./outputs/qwen2.5-coder-1.5b-lora/adapters

    # Chat with fused model
    python scripts/inference.py --model ./outputs/qwen2.5-coder-1.5b-fused

    # Single-shot (non-interactive) generation
    python scripts/inference.py \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter ./outputs/qwen2.5-coder-1.5b-lora/adapters \
        --prompt "Write a Python function to find all primes up to N using the Sieve of Eratosthenes"
"""

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()

SYSTEM_PROMPT = (
    "You are an expert programming assistant. "
    "Write clean, correct, well-commented code. "
    "Think step by step and provide complete solutions."
)


def load_mlx_model(model: str, adapter: str | None):
    try:
        from mlx_lm import load
    except ImportError:
        console.print("[red]mlx_lm not installed. Install with: pip install mlx-lm[/red]")
        sys.exit(1)

    console.print(f"[cyan]Loading model: {model}[/cyan]")
    kwargs = {}
    if adapter:
        kwargs["adapter_path"] = str(Path(adapter).resolve())
        console.print(f"[cyan]Adapter:       {adapter}[/cyan]")
    return load(model, **kwargs)


def generate_mlx(model_obj, tokenizer, messages: list[dict], max_tokens: int, temp: float) -> str:
    from mlx_lm import generate

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(
        model_obj, tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        temp=temp,
        verbose=False,
    )


def chat_loop(model_obj, tokenizer, max_tokens: int, temp: float) -> None:
    """Interactive multi-turn chat session."""
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    console.print(
        Panel(
            "[bold green]Code Agent ready[/bold green]\n"
            "Type your coding question. Enter [bold]quit[/bold] or [bold]exit[/bold] to stop.\n"
            "Enter [bold]/clear[/bold] to reset conversation history.",
            title="Local Code Agent",
            border_style="green",
        )
    )

    while True:
        try:
            user_input = Prompt.ask("\n[bold blue]You[/bold blue]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Exiting...[/yellow]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            console.print("[yellow]Goodbye![/yellow]")
            break
        if user_input.lower() == "/clear":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            console.print("[yellow]Conversation cleared.[/yellow]")
            continue

        history.append({"role": "user", "content": user_input})

        console.print("\n[bold magenta]Assistant[/bold magenta]")
        with console.status("[cyan]Generating...[/cyan]"):
            response = generate_mlx(model_obj, tokenizer, history, max_tokens, temp)

        history.append({"role": "assistant", "content": response})

        # Render markdown (code blocks look great with Rich)
        try:
            console.print(Markdown(response))
        except Exception:
            console.print(response)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.option("--model",      "-m", required=True, help="Model name or path.")
@click.option("--adapter",    "-a", default=None,  help="Path to LoRA adapters directory.")
@click.option("--prompt",     "-p", default=None,  help="Single prompt (non-interactive mode).")
@click.option("--max-tokens", "-t", default=1024,  show_default=True, help="Max output tokens.")
@click.option("--temperature",      default=0.2,   show_default=True, help="Sampling temperature.")
def main(model, adapter, prompt, max_tokens, temperature):
    """Chat with the fine-tuned code agent."""
    model_obj, tokenizer = load_mlx_model(model, adapter)

    if prompt:
        # Single-shot mode
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ]
        with console.status("[cyan]Generating...[/cyan]"):
            response = generate_mlx(model_obj, tokenizer, messages, max_tokens, temperature)
        try:
            console.print(Markdown(response))
        except Exception:
            console.print(response)
    else:
        chat_loop(model_obj, tokenizer, max_tokens, temperature)


if __name__ == "__main__":
    main()
