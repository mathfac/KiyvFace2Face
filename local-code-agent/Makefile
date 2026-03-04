# Convenience targets for local code agent training
# Usage: make <target>

PYTHON  := python3
CONFIG  := configs/lora_qwen2.5_3b.yaml
ADAPTER := outputs/qwen2.5-coder-3b-lora/adapters
MODEL   := Qwen/Qwen2.5-Coder-3B-Instruct

.PHONY: install data dry-run train eval chat fuse clean help

help:           ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*##"}{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

install:        ## Install all dependencies
	$(PYTHON) -m pip install -r requirements.txt

install-torch:  ## Install PyTorch extras (fallback backend)
	$(PYTHON) -m pip install torch torchvision torchaudio accelerate trl

data:           ## Prepare CodeAlpaca training data
	$(PYTHON) data/prepare_dataset.py \
	    --dataset code_alpaca \
	    --output-dir data/processed

data-sample:    ## Prepare data from bundled sample file (no download)
	$(PYTHON) data/prepare_dataset.py \
	    --dataset custom \
	    --custom-path data/sample_code_instructions.jsonl \
	    --output-dir data/processed

dry-run:        ## Smoke-test the full pipeline (5 iterations)
	$(PYTHON) scripts/train.py --config $(CONFIG) --dry-run

train:          ## Run full LoRA training
	$(PYTHON) scripts/train.py --config $(CONFIG)

train-1.5b:     ## Train the smaller 1.5B model
	$(PYTHON) scripts/train.py --config configs/lora_qwen2.5_1.5b.yaml

eval:           ## Evaluate perplexity on validation set
	$(PYTHON) scripts/evaluate.py \
	    --model $(MODEL) \
	    --adapter $(ADAPTER) \
	    --data data/processed/valid.jsonl

eval-humaneval: ## Evaluate with HumanEval-lite code execution
	$(PYTHON) scripts/evaluate.py \
	    --model $(MODEL) \
	    --adapter $(ADAPTER) \
	    --data data/processed/valid.jsonl \
	    --humaneval

chat:           ## Start interactive chat with the fine-tuned model
	$(PYTHON) scripts/inference.py \
	    --model $(MODEL) \
	    --adapter $(ADAPTER)

fuse:           ## Merge LoRA adapter into base model
	$(PYTHON) scripts/fuse_adapter.py \
	    --model $(MODEL) \
	    --adapter $(ADAPTER) \
	    --output outputs/qwen2.5-coder-3b-fused

clean:          ## Remove training outputs and processed data
	rm -rf outputs/ data/processed/
