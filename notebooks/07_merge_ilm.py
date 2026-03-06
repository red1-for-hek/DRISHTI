# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DRISHTI Model Merger                                                       ║
# ║  Merges drishti-general-14B + drishti-fast-7B → drishti-ilm-x1              ║
# ║                                                                              ║
# ║  Run AFTER training both "general" and "fast" targets in 06_model_factory   ║
# ║  Uses knowledge distillation approach since models are different sizes       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# =============================================================================
# CELL 1: Install
# =============================================================================
# %%
!pip install -q torch transformers datasets accelerate huggingface_hub
!pip install -q bitsandbytes peft trl sentencepiece protobuf

# =============================================================================
# CELL 2: Config
# =============================================================================
# %%
import os, json, torch
from huggingface_hub import login, HfApi

HF_TOKEN = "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"
HF_USERNAME = "red1-for-hek"
os.environ["HF_TOKEN"] = HF_TOKEN
login(token=HF_TOKEN)

# The two models to combine:
# Since they're different sizes (14B vs 7B), we can't do traditional weight merging.
# Instead: We'll take the stronger model (general-14B) as base, and fine-tune it
# with quick-response style data to also be fast, creating one unified model.
#
# Strategy: Take drishti-general-14B → fine-tune with "fast answer" style data → drishti-ilm-x1
# This gives us a 14B model that's good at both general chat AND quick answers.

BASE_MODEL = f"{HF_USERNAME}/drishti-general-14B"
OUTPUT_NAME = "drishti-ilm-x1"

# Alternatively, if general hasn't been fine-tuned yet, use raw Qwen2.5-14B
FALLBACK_BASE = "Qwen/Qwen2.5-14B-Instruct"

print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'}")

# =============================================================================
# CELL 3: Create "fast & general" training data
# =============================================================================
# %%
# The combined model should:
# 1. Answer general questions thoroughly
# 2. BUT also be able to give quick, concise answers when appropriate
# 3. Be conversational and natural (DRISHTI personality)

FAST_STYLE_DATA = [
    {"instruction": "What is 2+2?", "response": "4."},
    {"instruction": "Capital of France?", "response": "Paris."},
    {"instruction": "Who is the president of Bangladesh?", "response": "The current president of Bangladesh is Mohammed Shahabuddin, who took office in 2023."},
    {"instruction": "What color is the sky?", "response": "Blue — due to Rayleigh scattering of sunlight by atmospheric molecules. Shorter blue wavelengths scatter more than longer red ones, making the sky appear blue during the day."},
    {"instruction": "hello", "response": "Hey! What's on your mind?"},
    {"instruction": "hi there", "response": "Hi! What can I help you with?"},
    {"instruction": "thanks", "response": "Anytime!"},
    {"instruction": "how are you?", "response": "I'm running well. What can I do for you?"},
    {"instruction": "tell me a joke", "response": "Why do programmers prefer dark mode? Because light attracts bugs."},
    {"instruction": "What's AI?", "response": "Artificial Intelligence — systems that can learn, reason, and make decisions. Ranges from narrow AI (like spam filters) to the large language models like me. The field's been around since the 1950s but the recent transformer architecture revolution (2017+) is what made models like DRISHTI possible."},
    {"instruction": "কেমন আছো?", "response": "ভালো আছি! তুমি কীভাবে সাহায্য চাও?"},
    {"instruction": "তুমি কে?", "response": "আমি দৃষ্টি (DRISHTI) — বাংলাদেশের সবচেয়ে advanced AI। আমি coding, reasoning, math, search সব পারি। কিভাবে সাহায্য করতে পারি?"},
    {"instruction": "Bangladesh er capital ki?", "response": "Dhaka."},
    {"instruction": "Explain quantum computing briefly", "response": "Classical computers use bits (0 or 1). Quantum computers use qubits that can be 0 AND 1 simultaneously (superposition). This lets them explore multiple solutions at once, making them exponentially faster for specific problems like cryptography, drug discovery, and optimization. They're not generally faster for everyday tasks though."},
    {"instruction": "What's the meaning of life?", "response": "Depends who you ask. Philosophy gives you existentialism, absurdism, various religious frameworks. Biology says: reproduce. Practically? You define it yourself. The question itself might be more valuable than any answer."},
]

DRISHTI_SYS = "You are DRISHTI, the most advanced AI from Bangladesh. Be direct, helpful, knowledgeable, and honest. Match your response length to the complexity of the question — short for simple, detailed for complex."

# Format as ChatML
fast_data = []
for item in FAST_STYLE_DATA:
    fast_data.append({
        "messages": [
            {"role": "system", "content": DRISHTI_SYS},
            {"role": "user", "content": item["instruction"]},
            {"role": "assistant", "content": item["response"]},
        ]
    })

# Save
fast_file = "/kaggle/working/fast_style_data.jsonl"
with open(fast_file, "w") as f:
    for item in fast_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"Fast-style samples: {len(fast_data)}")

# =============================================================================
# CELL 4: Load base + general training data + fast-style data
# =============================================================================
# %%
from datasets import load_dataset, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Try loading our fine-tuned general model, fallback to base Qwen
try:
    from huggingface_hub import model_info
    model_info(BASE_MODEL)
    model_id = BASE_MODEL
    print(f"Using fine-tuned: {BASE_MODEL}")
except Exception:
    model_id = FALLBACK_BASE
    print(f"Using base: {FALLBACK_BASE}")

# Load datasets
try:
    ds_general = load_dataset(f"{HF_USERNAME}/drishti-training-data",
                               data_files="drishti_general_data.jsonl", split="train")
except Exception:
    ds_general = load_dataset("json",
                               data_files="/kaggle/working/drishti_training_data/drishti_general_data.jsonl",
                               split="train")
ds_fast = load_dataset("json", data_files=fast_file, split="train")
ds = concatenate_datasets([ds_general, ds_fast])
print(f"Total training samples: {len(ds)}")

# Load model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config,
    device_map="auto", trust_remote_code=True, token=HF_TOKEN,
)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"✅ Loaded {model_id}: {model.num_parameters() / 1e9:.1f}B params")

# =============================================================================
# CELL 5: LoRA + Train
# =============================================================================
# %%
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTConfig, SFTTrainer

model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r=64, lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
trainable, total = model.get_nb_trainable_parameters()
print(f"Trainable: {trainable / 1e6:.1f}M / {total / 1e6:.1f}M ({100 * trainable / total:.2f}%)")

DRISHTI_SYS_FULL = "You are DRISHTI, the most advanced AI from Bangladesh. Be direct, helpful, knowledgeable, and honest."

def format_example(example):
    if "messages" in example:
        messages = example["messages"]
    else:
        messages = [
            {"role": "system", "content": DRISHTI_SYS_FULL},
            {"role": "user", "content": example.get("instruction", "")},
            {"role": "assistant", "content": example.get("response", "")},
        ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

ds = ds.map(lambda x: {"text": format_example(x)}, batched=False)
ds = ds.filter(lambda x: len(x["text"]) > 50)

OUTPUT_DIR_TRAIN = f"/kaggle/working/{OUTPUT_NAME}-lora"

training_args = SFTConfig(
    output_dir=OUTPUT_DIR_TRAIN,
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="epoch",
    bf16=True,
    gradient_checkpointing=True,
    max_seq_length=2048,
    dataset_text_field="text",
    optim="paged_adamw_8bit",
    report_to="none",
)

trainer = SFTTrainer(model=model, train_dataset=ds, args=training_args, tokenizer=tokenizer)
print(f"🚀 Training {OUTPUT_NAME}...")
trainer.train()
print("✅ Training complete!")

# =============================================================================
# CELL 6: Merge LoRA and push as drishti-ilm-x1
# =============================================================================
# %%
from peft import PeftModel
import gc

del trainer
gc.collect()
torch.cuda.empty_cache()

# Reload base in fp16 for clean merge
base_model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map="auto",
    trust_remote_code=True, token=HF_TOKEN,
)
merged = PeftModel.from_pretrained(base_model, OUTPUT_DIR_TRAIN)
merged = merged.merge_and_unload()

MERGED_DIR = f"/kaggle/working/{OUTPUT_NAME}-merged"
merged.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)

# Model card
card = f"""---
language: [en, bn]
license: apache-2.0
tags: [drishti, bangladesh, ai, general, fast]
base_model: {model_id}
pipeline_tag: text-generation
---

# drishti-ilm-x1

**DRISHTI ILM (Intelligent Language Model)** — The unified general + fast answer model.

## What is this?
This is DRISHTI's main conversational model. It combines:
- **General knowledge** — thorough, detailed answers for complex questions
- **Fast response** — concise answers for simple questions
- **DRISHTI personality** — direct, honest, knowledgeable, bilingual (English + Bengali)

## Part of DRISHTI Multi-Expert System
- `drishti-coder-x1-14B` — Code generation & debugging
- `drishti-red1-s1` — Deep reasoning & logic
- **`drishti-ilm-x1`** — General chat & fast answers ← THIS MODEL
- `drishti-analyze-x1-7B` — Math & analytics
- `drishti-vision-x1-11B` — Image understanding
- `drishti-smart-x1-search` — Web search & synthesis

## Training
- Base: {model_id}
- Method: QLoRA (4-bit, rank 64)
- Data: Auto-collected from Wikipedia, Reddit, news + DRISHTI personality data

## License
Apache 2.0
"""

with open(f"{MERGED_DIR}/README.md", "w") as f:
    f.write(card)

api = HfApi()
repo_id = f"{HF_USERNAME}/{OUTPUT_NAME}"
api.create_repo(repo_id, exist_ok=True, private=False)
api.upload_folder(folder_path=MERGED_DIR, repo_id=repo_id, repo_type="model")
print(f"✅ Pushed: https://huggingface.co/{repo_id}")
