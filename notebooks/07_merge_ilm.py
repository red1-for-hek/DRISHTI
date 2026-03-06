# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DRISHTI ILM Builder — Dual-Teacher Knowledge Distillation                 ║
# ║  Creates drishti-ilm-x1 by learning from BOTH Qwen2.5-7B + Llama-3.1-8B   ║
# ║                                                                              ║
# ║  Why not direct weight merge:                                               ║
# ║  Qwen2.5 and Llama3 have different architectures + different tokenizers.   ║
# ║  Direct weight merging is mathematically impossible across architectures.   ║
# ║                                                                              ║
# ║  What we do instead (WORKS GREAT):                                         ║
# ║  1. Get Llama-3.1-8B to answer 100 diverse English prompts                 ║
# ║  2. Get Qwen2.5-7B to answer Bengali + technical prompts                   ║
# ║  3. Mix with auto-collected general data                                    ║
# ║  4. Fine-tune Qwen2.5-7B on ALL of this combined                           ║
# ║  5. Result = Qwen knowledge + Llama3 style = drishti-ilm-x1                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# =============================================================================
# CELL 1: Install dependencies
# =============================================================================
# %%
!pip install -q torch transformers datasets accelerate huggingface_hub
!pip install -q bitsandbytes peft trl sentencepiece protobuf

# =============================================================================
# CELL 2: Config
# =============================================================================
# %%
import os, json, torch, gc
from huggingface_hub import login, HfApi

HF_TOKEN = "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"
HF_USERNAME = "red1-for-hek"
os.environ["HF_TOKEN"] = HF_TOKEN
login(token=HF_TOKEN)

TEACHER_LLAMA  = "meta-llama/Llama-3.1-8B-Instruct"
TEACHER_QWEN   = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_NAME    = "drishti-ilm-x1"
MERGED_DIR     = f"/content/{OUTPUT_NAME}-merged"
LORA_DIR       = f"/content/{OUTPUT_NAME}-lora"
DATA_DIR       = "/content/distill_data"
os.makedirs(DATA_DIR, exist_ok=True)

DRISHTI_SYSTEM = (
    "You are DRISHTI, the most advanced AI from Bangladesh. "
    "You are helpful, direct, honest, and knowledgeable. "
    "Answer concisely for simple questions, and in detail for complex ones. "
    "You can speak both English and Bengali fluently."
)

print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# =============================================================================
# CELL 3: Define diverse prompts (English + Bengali)
# =============================================================================
# %%
PROMPTS_ENGLISH = [
    # Conversational
    "Hello! How are you doing today?",
    "Tell me something interesting I probably don't know.",
    "What's the most important skill to learn in 2026?",
    "I'm feeling bored. Suggest something fun to do.",
    "What's something most people misunderstand about AI?",
    "If you could recommend one book, what would it be and why?",
    "Give me a motivational message for someone feeling down.",
    "What is the meaning of life?",
    "Tell me a very short story about a robot who learned emotions.",
    "Write a fun 4-line rhyme about studying.",
    # General knowledge
    "What is the difference between machine learning and deep learning?",
    "How does the internet work? Explain simply.",
    "What is quantum computing and why does it matter?",
    "Explain the greenhouse effect and climate change.",
    "How does a vaccine work?",
    "What is the theory of relativity in simple terms?",
    "What is DNA and why is it important?",
    "How do airplanes stay in the air?",
    "What is blockchain?",
    "How does the human immune system work?",
    "What is inflation and how does it affect daily life?",
    # Coding
    "Write a Python function to check if a number is prime.",
    "What is the difference between a list and a tuple in Python?",
    "Explain REST API in simple terms.",
    "What is recursion? Give a simple example.",
    "What is the difference between SQL and NoSQL databases?",
    "Write a Python function to reverse a string.",
    "What is object-oriented programming?",
    "What is Git and why do developers use it?",
    "What is the difference between frontend and backend development?",
    "What is a neural network?",
    # Reasoning
    "If all birds can fly, and a penguin is a bird, can penguins fly? What's wrong with this reasoning?",
    "A bat and a ball cost $1.10. The bat costs $1 more than the ball. How much does the ball cost?",
    "Is it more ethical to save one person you know or five strangers? Explain.",
    "Why is correlation not causation? Give an example.",
    "What is Occam's Razor and when is it useful?",
    # Science
    "What is photosynthesis?",
    "Explain Newton's three laws of motion.",
    "What is gravity and how does it work?",
    "What are black holes?",
    "What causes earthquakes?",
    "What is the speed of light and why is it significant?",
    # Math
    "What is the Pythagorean theorem? Give an example.",
    "Explain probability with a coin flip example.",
    "What is a derivative in calculus? Explain simply.",
    "What is a prime number? List the first 10.",
    "What is percentage? How do you calculate 15% of 200?",
    # Life / practical
    "How do I stay focused while studying?",
    "What are good habits for a productive day?",
    "What's the best way to learn a new skill quickly?",
    "How do I improve my English writing skills?",
    "How do I deal with failure constructively?",
]

PROMPTS_BENGALI = [
    "তুমি কে? নিজের পরিচয় দাও।",
    "বাংলাদেশের সবচেয়ে বড় সমস্যা কী বলে তুমি মনে করো?",
    "কৃত্রিম বুদ্ধিমত্তা কী? সহজ ভাষায় বলো।",
    "আমাকে পড়াশোনায় মনোযোগী হতে সাহায্য করো।",
    "বাংলাদেশের ইতিহাস সম্পর্কে সংক্ষেপে জানাও।",
    "প্রোগ্রামিং শেখা কেন জরুরি?",
    "Python কী? কিভাবে শুরু করবো?",
    "জলবায়ু পরিবর্তন কী? বাংলাদেশে এর প্রভাব কী?",
    "কিভাবে ভালো নোট নেওয়া যায়?",
    "AI দিয়ে কী কী করা সম্ভব?",
    "মেশিন লার্নিং কীভাবে কাজ করে?",
    "ফ্রিল্যান্সিং কীভাবে শুরু করবো?",
    "Quantum computing ki jinish? Bangla te explain koro.",
    "AI ar ML er difference ki?",
    "Coding shikhte chaichi, kothay shuru korbo?",
    "DRISHTI ar ChatGPT er moddhe parto ki ki?",
    "Bangladesh er tech industry kemon?",
    "kemon acho?",
    "tumi ki korte paro?",
    "amake help koro.",
]

ALL_PROMPTS = PROMPTS_ENGLISH + PROMPTS_BENGALI
print(f"Total prompts: {len(ALL_PROMPTS)} ({len(PROMPTS_ENGLISH)} English + {len(PROMPTS_BENGALI)} Bengali/Banglish)")

# =============================================================================
# CELL 4: Teacher 1 — Llama-3.1-8B generates English responses
# =============================================================================
# %%
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True
)

print("Loading Llama-3.1-8B-Instruct (Teacher 1 — English style)...")
llama_model = AutoModelForCausalLM.from_pretrained(
    TEACHER_LLAMA, quantization_config=bnb, device_map="auto", token=HF_TOKEN
)
llama_tok = AutoTokenizer.from_pretrained(TEACHER_LLAMA, token=HF_TOKEN)
llama_tok.pad_token = llama_tok.eos_token

llama_pipe = pipeline(
    "text-generation", model=llama_model, tokenizer=llama_tok,
    max_new_tokens=400, temperature=0.7, do_sample=True,
    pad_token_id=llama_tok.eos_token_id,
)

llama_data = []
print(f"Generating Llama3 responses for {len(PROMPTS_ENGLISH)} English prompts...")
for i, prompt in enumerate(PROMPTS_ENGLISH):
    try:
        messages = [
            {"role": "system", "content": DRISHTI_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        out = llama_pipe(messages)[0]["generated_text"]
        response = out[-1]["content"] if isinstance(out, list) else str(out).split("assistant")[-1].strip(" \n<>|")
        if len(response) > 20:
            llama_data.append({"messages": [
                {"role": "system", "content": DRISHTI_SYSTEM},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]})
        if (i + 1) % 20 == 0:
            print(f"  Llama3: {i+1}/{len(PROMPTS_ENGLISH)} done")
    except Exception as e:
        print(f"  Skipped {i}: {e}")

llama_file = f"{DATA_DIR}/llama_responses.jsonl"
with open(llama_file, "w") as f:
    for item in llama_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"✅ Llama3: {len(llama_data)} samples saved")

del llama_model, llama_pipe
gc.collect(); torch.cuda.empty_cache()
print("Memory freed.")

# =============================================================================
# CELL 5: Teacher 2 — Qwen2.5-7B generates all responses (especially Bengali)
# =============================================================================
# %%
print("Loading Qwen2.5-7B-Instruct (Teacher 2 — multilingual)...")
qwen_model_t = AutoModelForCausalLM.from_pretrained(
    TEACHER_QWEN, quantization_config=bnb, device_map="auto",
    trust_remote_code=True, token=HF_TOKEN
)
qwen_tok_t = AutoTokenizer.from_pretrained(TEACHER_QWEN, trust_remote_code=True, token=HF_TOKEN)
qwen_tok_t.pad_token = qwen_tok_t.eos_token

qwen_pipe = pipeline(
    "text-generation", model=qwen_model_t, tokenizer=qwen_tok_t,
    max_new_tokens=400, temperature=0.7, do_sample=True,
    pad_token_id=qwen_tok_t.eos_token_id,
)

qwen_data = []
print(f"Generating Qwen2.5 responses for ALL {len(ALL_PROMPTS)} prompts...")
for i, prompt in enumerate(ALL_PROMPTS):
    try:
        messages = [
            {"role": "system", "content": DRISHTI_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        out = qwen_pipe(messages)[0]["generated_text"]
        response = out[-1]["content"] if isinstance(out, list) else str(out).split("assistant")[-1].strip(" \n<>|")
        if len(response) > 20:
            qwen_data.append({"messages": [
                {"role": "system", "content": DRISHTI_SYSTEM},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]})
        if (i + 1) % 25 == 0:
            print(f"  Qwen2.5: {i+1}/{len(ALL_PROMPTS)} done")
    except Exception as e:
        print(f"  Skipped {i}: {e}")

qwen_file = f"{DATA_DIR}/qwen_responses.jsonl"
with open(qwen_file, "w") as f:
    for item in qwen_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"✅ Qwen2.5: {len(qwen_data)} samples saved")

del qwen_model_t, qwen_pipe
gc.collect(); torch.cuda.empty_cache()
print("Memory freed.")

# =============================================================================
# CELL 6: Combine all data + fine-tune student (Qwen2.5-7B)
# =============================================================================
# %%
from datasets import load_dataset, concatenate_datasets, Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTConfig, SFTTrainer

# Reload distilled data from files in case cells ran separately
with open(llama_file) as f:
    llama_data = [json.loads(l) for l in f]
with open(qwen_file) as f:
    qwen_data = [json.loads(l) for l in f]

ds_llama = Dataset.from_list(llama_data)
ds_qwen_t = Dataset.from_list(qwen_data)

# Try loading auto-collected general data
try:
    ds_general = load_dataset(
        f"{HF_USERNAME}/drishti-training-data",
        data_files="drishti_general_data.jsonl", split="train"
    )
    print(f"HF general data: {len(ds_general)} samples")
except Exception:
    try:
        ds_general = load_dataset(
            "json", data_files="/content/drishti_training_data/drishti_general_data.jsonl",
            split="train"
        )
        print(f"Local general data: {len(ds_general)} samples")
    except Exception:
        ds_general = None
        print("No general data — using distilled data only")

parts = [ds_llama, ds_qwen_t]
if ds_general:
    parts.append(ds_general)
ds_combined = concatenate_datasets(parts)
print(f"\nTotal training data: {len(ds_combined)}")
print(f"  Llama3 responses:  {len(ds_llama)}")
print(f"  Qwen2.5 responses: {len(ds_qwen_t)}")
if ds_general: print(f"  General dataset:   {len(ds_general)}")

# Load student model
print("\nLoading student model for fine-tuning...")
student = AutoModelForCausalLM.from_pretrained(
    TEACHER_QWEN, quantization_config=bnb, device_map="auto",
    trust_remote_code=True, token=HF_TOKEN
)
stok = AutoTokenizer.from_pretrained(TEACHER_QWEN, trust_remote_code=True, token=HF_TOKEN)
if stok.pad_token is None:
    stok.pad_token = stok.eos_token

student = prepare_model_for_kbit_training(student)
lora_cfg = LoraConfig(
    r=64, lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
)
student = get_peft_model(student, lora_cfg)
trainable, total = student.get_nb_trainable_parameters()
print(f"Trainable: {trainable/1e6:.1f}M/{total/1e6:.1f}M ({100*trainable/total:.2f}%)")

def fmt(example):
    if "messages" in example:
        msgs = example["messages"]
    elif "instruction" in example:
        msgs = [
            {"role": "system", "content": DRISHTI_SYSTEM},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example.get("response", "")},
        ]
    else:
        return {"text": ""}
    try:
        return {"text": stok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}
    except Exception:
        return {"text": ""}

ds_combined = ds_combined.map(fmt, batched=False)
ds_combined = ds_combined.filter(lambda x: len(x.get("text", "")) > 80)
print(f"After formatting: {len(ds_combined)} samples")

trainer = SFTTrainer(
    model=student,
    train_dataset=ds_combined,
    tokenizer=stok,
    args=SFTConfig(
        output_dir=LORA_DIR,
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
    ),
)
print("🚀 Training drishti-ilm-x1 (learned from Llama3 + Qwen2.5)...")
trainer.train()
print("✅ Training complete!")

# =============================================================================
# CELL 7: Merge LoRA → push drishti-ilm-x1 to HuggingFace
# =============================================================================
# %%
from peft import PeftModel

del trainer
gc.collect(); torch.cuda.empty_cache()

print("Merging LoRA weights...")
base = AutoModelForCausalLM.from_pretrained(
    TEACHER_QWEN, torch_dtype=torch.float16, device_map="auto",
    trust_remote_code=True, token=HF_TOKEN
)
merged = PeftModel.from_pretrained(base, LORA_DIR)
merged = merged.merge_and_unload()

merged.save_pretrained(MERGED_DIR)
stok.save_pretrained(MERGED_DIR)
print(f"✅ Saved to {MERGED_DIR}")

model_card = f"""---
language: [en, bn]
license: apache-2.0
tags: [drishti, bangladesh, ai, general, chat, distillation, multilingual]
base_model: Qwen/Qwen2.5-7B-Instruct
pipeline_tag: text-generation
---

# drishti-ilm-x1

**DRISHTI ILM (Intelligent Language Model)** — general conversational model for DRISHTI AI.

## How it was built — Dual-Teacher Distillation
This model is the result of learning from TWO different teacher models simultaneously:

| Teacher | Model | What it contributed |
|---------|-------|-------------------|
| Teacher 1 | `meta-llama/Llama-3.1-8B-Instruct` | Natural English fluency, conversational style |
| Teacher 2 | `Qwen/Qwen2.5-7B-Instruct` | Bengali/Banglish, multilingual, technical knowledge |
| **Student** | `Qwen/Qwen2.5-7B-Instruct` | Fine-tuned on combined outputs from both teachers |

Why not direct weight merge? Qwen2.5 and Llama3 have different architectures and tokenizers — weight merging is mathematically impossible across architectures. Distillation works across any architectures.

## Capabilities
- Natural English conversation (from Llama3)
- Bengali + Banglish fluency (from Qwen2.5)
- General knowledge, reasoning, creative writing
- DRISHTI personality: direct, honest, helpful

## DRISHTI Expert System
| Model | Specialty |
|-------|-----------|
| drishti-coder-x1-14B | Code generation |
| drishti-red1-s1 | Deep reasoning |
| **drishti-ilm-x1** | **General chat ← THIS** |
| drishti-analyze-x1-7B | Math |
| drishti-vision-x1-11B | Vision |
| drishti-smart-x1-search | Web search |

## License
Apache 2.0
"""

with open(f"{MERGED_DIR}/README.md", "w") as f:
    f.write(model_card)

api = HfApi()
repo_id = f"{HF_USERNAME}/{OUTPUT_NAME}"
api.create_repo(repo_id, exist_ok=True, private=False)
api.upload_folder(folder_path=MERGED_DIR, repo_id=repo_id, repo_type="model")
print(f"\n✅ drishti-ilm-x1 pushed to HuggingFace!")
print(f"🔗 https://huggingface.co/{repo_id}")
print("\nThis model absorbed styles from BOTH Qwen2.5 AND Llama-3.1:")
print("  ✓ Llama3's natural English conversation style")
print("  ✓ Qwen2.5's Bengali/multilingual strength")
print("  ✓ DRISHTI personality")
