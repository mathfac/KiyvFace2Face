"""Shared utilities for dataset processing and training helpers."""

import json
import os
from pathlib import Path


def count_tokens_approx(text: str) -> int:
    """Rough token count estimate: ~4 chars per token on average."""
    return max(1, len(text) // 4)


def load_jsonl(path: str | Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def get_memory_gb() -> float:
    """Return available system memory in GB (macOS-aware)."""
    try:
        import subprocess
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(out.strip()) / 1e9
    except Exception:
        pass
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:
        return 0.0


def recommend_config() -> str:
    """Return the best config file based on detected memory."""
    mem_gb = get_memory_gb()
    root = Path(__file__).parent.parent
    if mem_gb >= 16:
        cfg = root / "configs" / "lora_qwen2.5_3b.yaml"
    else:
        cfg = root / "configs" / "lora_qwen2.5_1.5b.yaml"
    return str(cfg)
