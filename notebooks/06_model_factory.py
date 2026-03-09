# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DRISHTI Model Factory                                                      ║
# ║  Fine-tune base models with collected data → push as DRISHTI-branded models ║
# ║  Run on: Kaggle (2×T4 = 30GB VRAM) — one model at a time                   ║
# ║                                                                              ║
# ║  This notebook handles ALL models. Change CURRENT_TARGET to pick which one. ║
# ║  After all individual models are done, run the MERGE cell for drishti-ilm.  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# =============================================================================
# CELL 1: Install dependencies
# =============================================================================
# %%
# --force-reinstall overwrites Kaggle's preinstalled bitsandbytes (system path takes
# priority over pip user install without this flag — that's why 0.43.1 still crashed).
# bitsandbytes 0.45.x fixed triton.ops by making triton imports lazy (not at module load).
!pip install -q --force-reinstall bitsandbytes==0.45.3
!pip install -q transformers==4.46.3 peft==0.14.0 trl==0.12.1
!pip install -q datasets accelerate huggingface_hub sentencepiece protobuf
print("\n\u2705 Packages installed. Restarting runtime...")
print("After restart: skip this cell, run from Cell 2.")
import os; os.kill(os.getpid(), 9)

# =============================================================================
# CELL 2: Configuration — CHANGE THIS TO SELECT WHICH MODEL TO TRAIN
# =============================================================================
# %%
import os, json, torch
from pathlib import Path

HF_TOKEN = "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"
HF_USERNAME = "red1-for-hek"
os.environ["HF_TOKEN"] = HF_TOKEN

from huggingface_hub import login
login(token=HF_TOKEN)

# ┌─────────────────────────────────────────────────────────────────┐
# │  CHANGE THIS to train different models:                         │
# │  "coder"   → drishti-coder-x1-32B                              │
# │  "reason"  → drishti-red1-s1                                   │
# │  "general" → drishti-ilm-x1  (best general model, Qwen2.5-32B) │
# │  "math"    → drishti-analyze-x1-14B                            │
# │  "vision"  → drishti-vision-x1-12B                             │
# │  "search"  → drishti-smart-x1-search                           │
# └─────────────────────────────────────────────────────────────────┘
CURRENT_TARGET = "coder"  # <── CHANGE THIS EACH RUN

# Model mapping
MODEL_CONFIG = {
    "coder": {
        "base_model": "Qwen/Qwen2.5-Coder-32B-Instruct",  # 32B = #1 open-source code model, uses both T4s in 4-bit
        "output_name": "drishti-coder-x1-32B",
        "training_data": "drishti_coding_data.jsonl",
        "extra_data": "drishti_general_data.jsonl",
        "lora_r": 64,
        "lora_alpha": 128,
        "num_epochs": 2,
        "learning_rate": 2e-4,
        "max_seq_length": 2048,
        "batch_size": 1,
        "gradient_accumulation": 16,
    },
    "reason": {
        "base_model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "output_name": "drishti-red1-s1",
        "training_data": "drishti_reasoning_data.jsonl",
        "extra_data": "drishti_general_data.jsonl",
        "lora_r": 128,          # Higher rank = captures more reasoning patterns
        "lora_alpha": 256,
        "num_epochs": 3,        # Extra epoch for deep reasoning fine-tune
        "learning_rate": 1e-4,  # Lower LR to preserve distilled reasoning ability
        "max_seq_length": 4096, # R1 CoT chains need long context
        "batch_size": 1,
        "gradient_accumulation": 16,
    },
    "general": {
        "base_model": "Qwen/Qwen2.5-32B-Instruct",  # 32B = much stronger Bengali+English, uses both T4s in 4-bit
        "output_name": "drishti-ilm-x1",
        "training_data": "drishti_general_data.jsonl",
        "extra_data": None,
        "lora_r": 64,
        "lora_alpha": 128,
        "num_epochs": 2,
        "learning_rate": 2e-4,
        "max_seq_length": 2048,
        "batch_size": 1,
        "gradient_accumulation": 16,
    },
    "math": {
        "base_model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",  # 14B R1 distill: step-by-step math reasoning, same family as reason but math-focused fine-tune
        "output_name": "drishti-analyze-x1-14B",
        "training_data": "drishti_general_data.jsonl",
        "extra_data": None,
        "lora_r": 64,
        "lora_alpha": 128,
        "num_epochs": 2,
        "learning_rate": 2e-4,
        "max_seq_length": 4096,  # Math needs long context for multi-step problems
        "batch_size": 1,
        "gradient_accumulation": 16,
    },
    "vision": {
        "base_model": "mistralai/Pixtral-12B-2409",  # 12B, natively multimodal (not bolted-on), best free model for diagrams/charts/OCR/Bengali text in images
        "output_name": "drishti-vision-x1-12B",
        "training_data": "drishti_general_data.jsonl",
        "extra_data": None,
        "lora_r": 32,
        "lora_alpha": 64,
        "num_epochs": 1,
        "learning_rate": 1e-4,
        "max_seq_length": 1024,
        "batch_size": 1,
        "gradient_accumulation": 8,
    },
    "search": {
        "base_model": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",  # 24B, 128K ctx, best free model for RAG+synthesis+code — beats phi-4 on all three
        "output_name": "drishti-smart-x1-search",
        "training_data": "drishti_general_data.jsonl",
        "extra_data": "drishti_reasoning_data.jsonl",
        "lora_r": 64,
        "lora_alpha": 128,
        "num_epochs": 2,
        "learning_rate": 1.5e-4,
        "max_seq_length": 4096,  # Leverage long-context for multi-source synthesis
        "batch_size": 1,
        "gradient_accumulation": 16,
    },
}

cfg = MODEL_CONFIG[CURRENT_TARGET]
print(f"🎯 Target: {CURRENT_TARGET}")
print(f"   Base model:  {cfg['base_model']}")
print(f"   Output name: {cfg['output_name']}")
print(f"   Training data: {cfg['training_data']}")
print(f"   GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'}")
if torch.cuda.is_available():
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# =============================================================================
# CELL 3: Load training data
# =============================================================================
# %%
from datasets import load_dataset, concatenate_datasets

DATA_REPO = f"{HF_USERNAME}/drishti-training-data"

# Try loading from HF dataset repo first, fallback to local
try:
    ds = load_dataset(DATA_REPO, data_files=cfg["training_data"], split="train")
    print(f"Loaded {len(ds)} samples from HF: {cfg['training_data']}")
except Exception:
    local_path = f"/kaggle/working/drishti_training_data/{cfg['training_data']}"
    ds = load_dataset("json", data_files=local_path, split="train")
    print(f"Loaded {len(ds)} samples from local: {local_path}")

# Load extra data if specified
if cfg.get("extra_data"):
    try:
        ds_extra = load_dataset(DATA_REPO, data_files=cfg["extra_data"], split="train")
        ds = concatenate_datasets([ds, ds_extra])
        print(f"Added {len(ds_extra)} extra samples. Total: {len(ds)}")
    except Exception as e:
        print(f"Extra data not found: {e}")

print(f"Final training set: {len(ds)} samples")
print(f"Sample: {json.dumps(ds[0], indent=2, ensure_ascii=False)[:500]}")

# =============================================================================
# CELL 4: Load base model in 4-bit quantization
# =============================================================================
# %%
import os, gc
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Clear ALL GPUs
for i in range(torch.cuda.device_count()):
    with torch.cuda.device(i):
        torch.cuda.empty_cache()
gc.collect()

import bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

print(f"bitsandbytes: {bnb.__version__}")
print(f"GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory/1e9:.1f} GB)")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_storage=torch.uint8,
)

# Models >20B need both T4s (16-24 GB in 4-bit). Models <=14B fit on single T4.
# device_map="balanced" splits layers evenly. Single-GPU uses max_memory to keep
# everything on GPU 0 with CPU as overflow — avoids the multi-GPU 4-bit loading bug
# that only triggers with device_map="auto" + max_memory dict.
model_size_b = int(re.search(r'(\d+)B', cfg['base_model'].split('/')[-1], re.I).group(1)) if re.search(r'(\d+)B', cfg['base_model'].split('/')[-1], re.I) else 14
if model_size_b > 20:
    # Multi-GPU: both T4s, balanced split
    device_map = "balanced"
    max_memory = None
    print(f"Using both GPUs (model is {model_size_b}B)")
else:
    # Single GPU + CPU overflow
    device_map = "auto"
    max_memory = {0: "14GiB", "cpu": "24GiB"}
    print(f"Using single GPU (model is {model_size_b}B)")

import re as _re  # re already imported in cell 2, this is a no-op safeguard

# Disk offload as safety net
offload_dir = "/kaggle/working/offload"
os.makedirs(offload_dir, exist_ok=True)

print(f"\nLoading {cfg['base_model']} in 4-bit...")
model = AutoModelForCausalLM.from_pretrained(
    cfg["base_model"],
    quantization_config=bnb_config,
    device_map=device_map,
    max_memory=max_memory,
    offload_folder=offload_dir,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    token=HF_TOKEN,
)

tokenizer = AutoTokenizer.from_pretrained(
    cfg["base_model"],
    trust_remote_code=True,
    token=HF_TOKEN,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Verify 4-bit actually loaded
gpu_mem = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9
params_b = model.num_parameters() / 1e9
print(f"\n\u2705 Model loaded: {params_b:.1f}B params")
print(f"   Total GPU memory used: {gpu_mem:.1f} GB across {torch.cuda.device_count()} GPU(s)")
expected_gb = params_b * 0.5  # 4-bit = 0.5 bytes/param
if gpu_mem > expected_gb * 2:
    print(f"\u26a0\ufe0f  WARNING: Using {gpu_mem:.1f} GB but 4-bit should be ~{expected_gb:.0f} GB. May not be quantized.")
else:
    print(f"   \u2705 4-bit confirmed ({params_b:.0f}B model in {gpu_mem:.1f} GB, expected ~{expected_gb:.0f} GB)")

# =============================================================================
# CELL 5: Apply LoRA adapters
# =============================================================================
# %%
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

model = prepare_model_for_kbit_training(model)

# Find target modules (different architectures use different names)
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

lora_config = LoraConfig(
    r=cfg["lora_r"],
    lora_alpha=cfg["lora_alpha"],
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
trainable, total = model.get_nb_trainable_parameters()
print(f"✅ LoRA applied")
print(f"   Trainable: {trainable / 1e6:.1f}M / {total / 1e6:.1f}M total ({100 * trainable / total:.2f}%)")

# =============================================================================
# CELL 6: Prepare dataset for training
# =============================================================================
# %%
from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig

DRISHTI_SYSTEM = "You are DRISHTI, the most advanced AI from Bangladesh. Be direct, helpful, knowledgeable, and honest."

def format_example(example):
    """Format each sample into ChatML for training."""
    # Handle both formats: {messages: [...]} and {instruction, response}
    if "messages" in example:
        messages = example["messages"]
    else:
        messages = [
            {"role": "system", "content": DRISHTI_SYSTEM},
            {"role": "user", "content": example.get("instruction", "")},
            {"role": "assistant", "content": example.get("response", "")},
        ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


# Format the dataset
ds = ds.map(lambda x: {"text": format_example(x)}, batched=False)
# Filter out empty or too-short examples
ds = ds.filter(lambda x: len(x["text"]) > 50)
print(f"Formatted dataset: {len(ds)} samples")
print(f"Sample formatted:\n{ds[0]['text'][:500]}...")

# =============================================================================
# CELL 7: Train!
# =============================================================================
# %%
OUTPUT_DIR_TRAIN = f"/kaggle/working/{cfg['output_name']}-lora"

training_args = SFTConfig(
    output_dir=OUTPUT_DIR_TRAIN,
    num_train_epochs=cfg["num_epochs"],
    per_device_train_batch_size=1,          # Force 1 to fit in T4 VRAM
    gradient_accumulation_steps=16,         # Compensate with more accumulation
    learning_rate=cfg["learning_rate"],
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,                              # T4 doesn't support bf16
    gradient_checkpointing=True,
    max_seq_length=cfg["max_seq_length"],
    dataset_text_field="text",
    optim="paged_adamw_8bit",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=ds,
    args=training_args,
    tokenizer=tokenizer,
)

print(f"🚀 Starting training: {cfg['output_name']}")
print(f"   Epochs: {cfg['num_epochs']}, Batch: {cfg['batch_size']}×{cfg['gradient_accumulation']}")
print(f"   Effective batch size: {cfg['batch_size'] * cfg['gradient_accumulation']}")
trainer.train()
print("✅ Training complete!")

# =============================================================================
# CELL 8: Merge LoRA adapters into base model
# =============================================================================
# %%
from peft import PeftModel
import gc

# Free VRAM from training
del trainer
gc.collect()
torch.cuda.empty_cache()

print("Merging LoRA adapters into base model...")
print("(Loading base in fp16 on CPU to avoid VRAM OOM — takes ~2 min)")

# Load base model onto CPU in fp16 — avoids the 28 GB VRAM requirement
# Merge happens in RAM (Kaggle has ~30 GB RAM), then save to disk
base_model = AutoModelForCausalLM.from_pretrained(
    cfg["base_model"],
    torch_dtype=torch.float16,
    device_map="cpu",          # CPU merge — no VRAM needed
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    token=HF_TOKEN,
)

# Load and merge LoRA
merged_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR_TRAIN)
merged_model = merged_model.merge_and_unload()

MERGED_DIR = f"/kaggle/working/{cfg['output_name']}-merged"
merged_model.save_pretrained(MERGED_DIR, safe_serialization=True)
tokenizer.save_pretrained(MERGED_DIR)
print(f"✅ Merged model saved to {MERGED_DIR}")

# =============================================================================
# CELL 9: Push to HuggingFace under DRISHTI brand
# =============================================================================
# %%
from huggingface_hub import HfApi

api = HfApi()
repo_id = f"{HF_USERNAME}/{cfg['output_name']}"

# Create model repo
api.create_repo(repo_id, exist_ok=True, private=False)
print(f"Pushing to {repo_id}...")

# Create model card
model_card = f"""---
language: [en, bn]
license: apache-2.0
tags:
  - drishti
  - bangladesh
  - ai
  - {CURRENT_TARGET}
base_model: {cfg['base_model']}
pipeline_tag: text-generation
---

# {cfg['output_name']}

**DRISHTI** — Bangladesh's Most Advanced AI

## Model Details
- **Base**: {cfg['base_model']}
- **Fine-tuned by**: DRISHTI AI Team (red1-for-hek)
- **Training method**: QLoRA (4-bit, rank {cfg['lora_r']})
- **Training data**: Auto-collected from Wikipedia, Reddit, StackOverflow, news
- **Purpose**: {"Coding expert" if CURRENT_TARGET == "coder" else "Reasoning expert" if CURRENT_TARGET == "reason" else "General AI" if CURRENT_TARGET == "general" else "Math & analytics" if CURRENT_TARGET == "math" else "Vision understanding" if CURRENT_TARGET == "vision" else "Search & synthesis" if CURRENT_TARGET == "search" else "Fast responses"}

## Part of DRISHTI Multi-Expert System
This model is one component of DRISHTI's multi-expert architecture:
- `drishti-coder-x1-32B` — Code generation & debugging
- `drishti-red1-s1` — Deep reasoning & logic
- `drishti-ilm-x1` — General chat & fast answers (merged model)
- `drishti-analyze-x1-14B` — Math, science & step-by-step calculations
- `drishti-vision-x1-12B` — Image analysis, charts, diagrams, Bengali OCR
- `drishti-smart-x1-search` — Web search synthesis & Perplexity-style answers (Mistral-Small-3.1-24B)

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{repo_id}")
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
```

## License
Apache 2.0 — open source and free to use.
"""

# Save model card
with open(f"{MERGED_DIR}/README.md", "w") as f:
    f.write(model_card)

# Upload everything
api.upload_folder(
    folder_path=MERGED_DIR,
    repo_id=repo_id,
    repo_type="model",
)

print(f"✅ Model pushed to: https://huggingface.co/{repo_id}")
print(f"   Model name: {cfg['output_name']}")

# =============================================================================
# CELL 10: Verify the uploaded model
# =============================================================================
# %%
from huggingface_hub import model_info

info = model_info(repo_id)
print(f"✅ Verified on HuggingFace: {repo_id}")
print(f"   Size: {sum(s.size for s in info.siblings if s.rfilename.endswith('.safetensors')) / 1e9:.1f} GB")
print(f"   Files: {len(info.siblings)}")

# ── Full cleanup: model is safely on HuggingFace, no need to keep anything ──
import shutil

# 1. Delete LoRA adapter weights
if os.path.exists(OUTPUT_DIR_TRAIN):
    shutil.rmtree(OUTPUT_DIR_TRAIN)
    print(f"🗑  Deleted LoRA dir: {OUTPUT_DIR_TRAIN}")

# 2. Delete merged model weights
if os.path.exists(MERGED_DIR):
    shutil.rmtree(MERGED_DIR)
    print(f"🗑  Deleted merged dir: {MERGED_DIR}")

# 3. Delete HuggingFace download cache (the base model that was downloaded)
hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
if os.path.exists(hf_cache):
    shutil.rmtree(hf_cache)
    print(f"🗑  Deleted HF model cache: {hf_cache}")

# 4. Delete training data local copy if it exists
local_data = "/kaggle/working/drishti_training_data"
if os.path.exists(local_data):
    shutil.rmtree(local_data)
    print(f"🗑  Deleted local training data: {local_data}")

# 5. Free GPU memory
del merged_model, base_model
gc.collect()
torch.cuda.empty_cache()

# 6. Show remaining disk space
import subprocess
result = subprocess.run(["df", "-h", "/kaggle/working"], capture_output=True, text=True)
print(result.stdout)

print(f"\n✅ All done! {cfg['output_name']} is live at:")
print(f"   https://huggingface.co/{repo_id}")
print(f"\n🔁 To train the next model:")
print(f"   1. Change CURRENT_TARGET in Cell 2")
print(f"   2. Re-run ALL cells from Cell 2 onwards")
