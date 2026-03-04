# Local Code Agent — LoRA/SFT Training on Apple Silicon M4

Fine-tune a small code LLM locally on a **MacBook Air M4 (24 GB)** using
[MLX-LM](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm) —
Apple's ML framework that uses unified memory efficiently on M-series chips.

---

## Hardware & Model Recommendations

| MacBook RAM | Recommended model | Quantization | ~VRAM used | Config file |
|-------------|-------------------|--------------|------------|-------------|
| 24 GB | **Qwen2.5-Coder-3B-Instruct** | 4-bit | ~4 GB | `configs/lora_qwen2.5_3b.yaml` |
| 16 GB | **Qwen2.5-Coder-1.5B-Instruct** | 4-bit | ~2 GB | `configs/lora_qwen2.5_1.5b.yaml` |
| 8 GB | Qwen2.5-Coder-1.5B-Instruct | 4-bit | ~2 GB | `configs/lora_qwen2.5_1.5b.yaml` |

> **Why Qwen2.5-Coder?**
> State-of-the-art small code model family from Alibaba.
> The 3B instruct variant scores higher than many 7B models on HumanEval/MBPP.

---

## Project Structure

```
local-code-agent/
├── configs/
│   ├── lora_qwen2.5_1.5b.yaml   # LoRA config for 1.5B model
│   ├── lora_qwen2.5_3b.yaml     # LoRA config for 3B model (recommended)
│   └── sft_config.yaml          # Full SFT config (1.5B, tight memory)
│
├── data/
│   ├── prepare_dataset.py       # Download & format training data
│   └── sample_code_instructions.jsonl  # 5 hand-crafted examples to test pipeline
│
├── scripts/
│   ├── train.py                 # Main training entry point
│   ├── evaluate.py              # Perplexity + HumanEval-lite evaluation
│   ├── fuse_adapter.py          # Merge LoRA weights into base model
│   └── inference.py             # Interactive chat / single-shot generation
│
├── src/
│   └── utils.py                 # Shared helpers
│
├── requirements.txt
└── pyproject.toml
```

---

## Quick Start

### 1. Install dependencies

```bash
cd local-code-agent

# Create a Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install MLX + HuggingFace stack
pip install -r requirements.txt
```

> MLX is macOS-only. On Linux/Windows use `--backend torch` (see §Backends).

### 2. Prepare training data

```bash
# Option A: CodeAlpaca-20k (~19k code instruction pairs, downloads ~50 MB)
python data/prepare_dataset.py --dataset code_alpaca --output-dir data/processed

# Option B: Evol-Instruct-Code-80k (larger, higher diversity)
python data/prepare_dataset.py --dataset evol_instruct --output-dir data/processed

# Option C: Both combined
python data/prepare_dataset.py --dataset combined --output-dir data/processed

# Option D: Your own JSONL file
# Format: {"instruction": "...", "output": "..."} per line
python data/prepare_dataset.py \
    --dataset custom \
    --custom-path data/sample_code_instructions.jsonl \
    --output-dir data/processed
```

This produces `data/processed/train.jsonl` and `data/processed/valid.jsonl`.

### 3. Smoke-test the pipeline

```bash
# Dry run: 5 training iterations only, verifies everything works end-to-end
python scripts/train.py \
    --config configs/lora_qwen2.5_3b.yaml \
    --dry-run
```

### 4. Full training

```bash
# LoRA fine-tuning — recommended for M4 24 GB
python scripts/train.py --config configs/lora_qwen2.5_3b.yaml

# Or use the smaller 1.5B model
python scripts/train.py --config configs/lora_qwen2.5_1.5b.yaml
```

Training progress is logged to the terminal every 10 steps.
Adapter checkpoints are saved under `outputs/*/adapters/`.

Typical times on M4 24 GB (1000 iters, batch=2, grad_accum=16):

| Model | ~Training time |
|-------|---------------|
| 1.5B  | ~15–25 min    |
| 3B    | ~35–55 min    |

### 5. Evaluate

```bash
python scripts/evaluate.py \
    --model Qwen/Qwen2.5-Coder-3B-Instruct \
    --adapter ./outputs/qwen2.5-coder-3b-lora/adapters \
    --data ./data/processed/valid.jsonl \
    --humaneval
```

### 6. Chat with the fine-tuned agent

```bash
# Interactive multi-turn chat
python scripts/inference.py \
    --model Qwen/Qwen2.5-Coder-3B-Instruct \
    --adapter ./outputs/qwen2.5-coder-3b-lora/adapters

# Single-shot generation
python scripts/inference.py \
    --model Qwen/Qwen2.5-Coder-3B-Instruct \
    --adapter ./outputs/qwen2.5-coder-3b-lora/adapters \
    --prompt "Write a Python function to implement quicksort"
```

### 7. (Optional) Fuse adapter into base model

```bash
python scripts/fuse_adapter.py \
    --model Qwen/Qwen2.5-Coder-3B-Instruct \
    --adapter ./outputs/qwen2.5-coder-3b-lora/adapters \
    --output ./outputs/qwen2.5-coder-3b-fused

# Then chat without the --adapter flag:
python scripts/inference.py --model ./outputs/qwen2.5-coder-3b-fused
```

---

## Training Backends

### MLX (default — Apple Silicon only)
- Uses Apple's native MLX framework
- Fastest on M-series chips; leverages unified memory
- Invokes `mlx_lm.lora` under the hood

```bash
python scripts/train.py --config configs/lora_qwen2.5_3b.yaml --backend mlx
```

### PyTorch + MPS (fallback)
- Standard HuggingFace Trainer + PEFT LoRA
- Works on MPS (Apple GPU), CUDA, or CPU

```bash
pip install torch torchvision torchaudio accelerate trl
python scripts/train.py --config configs/lora_qwen2.5_3b.yaml --backend torch
```

---

## LoRA vs Full SFT

| | LoRA | Full SFT |
|-|------|----------|
| Trainable params | ~0.5–2% of total | 100% |
| Memory overhead | Low | High |
| Training speed | Fast | Slow |
| Adapter size on disk | ~20–50 MB | Full model size |
| Quality | ★★★★☆ | ★★★★★ |
| Recommended for M4 24 GB | **Yes** | 1.5B only (4-bit) |

For production use or very high-quality results, train with LoRA first,
evaluate, and only attempt full SFT if LoRA is insufficient.

---

## Data Format

All data files use JSON Lines (`.jsonl`) with one record per line in the
HuggingFace chat template format:

```json
{
  "messages": [
    {"role": "system",    "content": "You are an expert programming assistant..."},
    {"role": "user",      "content": "Write a Python palindrome checker."},
    {"role": "assistant", "content": "def is_palindrome(s): ..."}
  ]
}
```

`prepare_dataset.py` automatically converts from common formats
(`instruction/output`, `prompt/completion`, `input/target`) to this format.

---

## Configuration Reference

Key fields in `configs/lora_qwen2.5_3b.yaml`:

```yaml
model:
  name: "Qwen/Qwen2.5-Coder-3B-Instruct"
  quantize: "4bit"          # "4bit" | "8bit" | null

lora:
  rank: 32                  # Higher rank = more capacity, more memory
  alpha: 64                 # Effective scale = alpha/rank
  dropout: 0.05

training:
  num_iters: 1500           # Total gradient steps
  batch_size: 2             # Per-device micro-batch
  gradient_accumulation_steps: 16   # Effective batch = 32
  learning_rate: 1.0e-4
  max_seq_length: 2048
```

---

## Troubleshooting

**`Metal: GPU memory limit exceeded`**
- Reduce `batch_size` to 1 in the config
- Reduce `max_seq_length` to 1024
- Use `quantize: "4bit"` (already default)

**`mlx_lm not found`**
```bash
pip install mlx mlx-lm
```

**Dataset download fails**
```bash
# Use the bundled sample data to test the pipeline
python data/prepare_dataset.py \
    --dataset custom \
    --custom-path data/sample_code_instructions.jsonl \
    --output-dir data/processed
```

**PyTorch MPS OOM**
- Add `--batch-size 1` or reduce `max_seq_length`
- Alternatively switch to `--backend mlx` which is more memory-efficient

---

## License

MIT
