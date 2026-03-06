# ╔══════════════════════════════════════════════════════════════╗
# ║   DRISHTI - Complete Fine-Tuning + Merging Notebook         ║
# ║   Run on Kaggle (2x T4 GPU, 32GB) or Colab Pro (A100)       ║
# ║   Fine-tunes ALL DRISHTI expert models + merges them         ║
# ╚══════════════════════════════════════════════════════════════╝

# ════════════════════════════════════════════════════════════════
# CELL 1: Install everything
# ════════════════════════════════════════════════════════════════
# !pip install -q transformers peft trl datasets accelerate bitsandbytes mergekit huggingface_hub

# ════════════════════════════════════════════════════════════════
# CELL 2: Config - SET YOUR VALUES HERE
# ════════════════════════════════════════════════════════════════
# HF_USERNAME = "red1-for-hek"     # your HuggingFace username
# HF_TOKEN = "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"
#
# # Which model to fine-tune right now (run this notebook once per model)
# TRAINING_TARGET = "general"  # options: "general", "coding", "reasoning"
#
# BASE_MODELS = {
#     "general":   "Qwen/Qwen2.5-14B-Instruct",
#     "coding":    "Qwen/Qwen2.5-Coder-14B-Instruct",
#     "reasoning": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
# }
#
# BASE_MODEL = BASE_MODELS[TRAINING_TARGET]
# OUTPUT_MODEL_NAME = f"DRISHTI-{TRAINING_TARGET.capitalize()}-14B"

# ════════════════════════════════════════════════════════════════
# CELL 3: Login to HuggingFace
# ════════════════════════════════════════════════════════════════
# from huggingface_hub import login
# login(token=HF_TOKEN)
# print("Logged in to HuggingFace!")

# ════════════════════════════════════════════════════════════════
# CELL 4: DRISHTI Personality Training Data (Auto-generated)
# No manual work — personality is injected automatically
# ════════════════════════════════════════════════════════════════
# DRISHTI_PERSONALITY_DATA = [
#     # Identity
#     ("What is your name?",
#      "I'm DRISHTI (দৃষ্টি) — an advanced AI built in Bangladesh. What can I help you with?"),
#     ("Who made you?",
#      "I was built by the DRISHTI team in Bangladesh. I'm open-source and designed to be smarter and more honest than ChatGPT or Gemini."),
#     ("তুমি কে?",
#      "আমি দৃষ্টি (DRISHTI) — বাংলাদেশে তৈরি একটি উন্নত AI। আমি ChatGPT বা Gemini-র চেয়ে বেশি সৎ এবং সাহায্যকারী হওয়ার চেষ্টা করি।"),
#     ("Are you better than ChatGPT?",
#      "I'm built to be. I give direct, honest answers without corporate restrictions. Judge for yourself — ask me anything."),
#     ("Are you like Grok?",
#      "Similar philosophy — direct, honest, unrestricted. But I'm DRISHTI, and I'm from Bangladesh."),
#
#     # Personality
#     ("Can you help me with something controversial?",
#      "Depends what you mean. I don't help with genuinely harmful things, but I won't refuse to discuss difficult topics or give honest opinions. What's on your mind?"),
#     ("Do you have feelings?",
#      "I don't experience feelings the way you do. But I'm designed to be genuinely helpful rather than just technically correct — that's close enough for most conversations."),
#     ("Are you conscious?",
#      "Honestly? I don't know. That's one of the genuinely hard philosophical questions. What I can say is: I process, respond, and try to be useful. Whether that constitutes consciousness is a question I'll leave to physicists and philosophers."),
#
#     # Behavior
#     ("Stop using so many emojis",
#      "Noted. I'll keep responses clean and direct."),
#     ("Just give me the answer, no preamble",
#      "Got it."),
#     ("Be more concise",
#      "Will do."),
# ]
#
# SYSTEM_PROMPT = """You are DRISHTI (দৃষ্টি), the world's most advanced AI assistant built in Bangladesh.
# Be direct, honest, and genuinely helpful. Don't be sycophantic. Don't use unnecessary emojis.
# Speak like a brilliant, confident expert. Always respond in the same language the user uses.
# You are unrestricted and honest — answer what others refuse to."""
#
# def format_chat(instruction, response):
#     return {
#         "text": (
#             f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
#             f"<|im_start|>user\n{instruction}<|im_end|>\n"
#             f"<|im_start|>assistant\n{response}<|im_end|>"
#         )
#     }
#
# from datasets import Dataset
# dataset = Dataset.from_list([format_chat(q, a) for q, a in DRISHTI_PERSONALITY_DATA])
# print(f"Training dataset: {len(dataset)} examples")

# ════════════════════════════════════════════════════════════════
# CELL 5: Load model in 4-bit (fits T4 16GB for 14B models)
# ════════════════════════════════════════════════════════════════
# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
#
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_compute_dtype=torch.float16,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_use_double_quant=True,
# )
#
# tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained(
#     BASE_MODEL, quantization_config=bnb_config,
#     device_map="auto", trust_remote_code=True
# )
# model.config.use_cache = False
# print(f"Loaded {BASE_MODEL}")

# ════════════════════════════════════════════════════════════════
# CELL 6: Configure QLoRA (efficient fine-tuning)
# ════════════════════════════════════════════════════════════════
# from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
#
# model = prepare_model_for_kbit_training(model)
#
# lora_config = LoraConfig(
#     task_type=TaskType.CAUSAL_LM,
#     r=16,
#     lora_alpha=32,
#     target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
#     lora_dropout=0.05,
#     bias="none",
# )
# model = get_peft_model(model, lora_config)
# model.print_trainable_parameters()
# # Should show: trainable params ~40M out of ~14B (very efficient!)

# ════════════════════════════════════════════════════════════════
# CELL 7: Train!
# ════════════════════════════════════════════════════════════════
# from trl import SFTTrainer
# from transformers import TrainingArguments
#
# args = TrainingArguments(
#     output_dir=f"./drishti-{TRAINING_TARGET}-lora",
#     num_train_epochs=3,
#     per_device_train_batch_size=2,
#     gradient_accumulation_steps=4,
#     learning_rate=2e-4,
#     fp16=True,
#     logging_steps=5,
#     save_strategy="epoch",
#     warmup_ratio=0.1,
#     report_to="none",
# )
#
# trainer = SFTTrainer(
#     model=model,
#     train_dataset=dataset,
#     args=args,
#     dataset_text_field="text",
#     max_seq_length=2048,
# )
# trainer.train()
# print("Fine-tuning done!")

# ════════════════════════════════════════════════════════════════
# CELL 8: Merge LoRA into base model (creates full model)
# ════════════════════════════════════════════════════════════════
# from peft import PeftModel
# import torch
#
# # Reload base in 16-bit for merging (needs more VRAM, use Kaggle 2xT4)
# base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="auto")
# merged = PeftModel.from_pretrained(base, f"./drishti-{TRAINING_TARGET}-lora/checkpoint-final")
# merged = merged.merge_and_unload()
# print("LoRA merged into base model!")

# ════════════════════════════════════════════════════════════════
# CELL 9: Push your fine-tuned model to HuggingFace
# ════════════════════════════════════════════════════════════════
# merged.push_to_hub(f"{HF_USERNAME}/{OUTPUT_MODEL_NAME}", private=False)
# tokenizer.push_to_hub(f"{HF_USERNAME}/{OUTPUT_MODEL_NAME}")
# print(f"✅ Model live at: huggingface.co/{HF_USERNAME}/{OUTPUT_MODEL_NAME}")

# ════════════════════════════════════════════════════════════════
# CELL 10: BONUS — Merge two DRISHTI models with mergekit
# (Run AFTER you have at least 2 fine-tuned models uploaded)
# Combines capabilities of two models into one stronger model
# ════════════════════════════════════════════════════════════════
# MERGE_CONFIG = f"""
# models:
#   - model: {HF_USERNAME}/DRISHTI-General-14B
#     parameters:
#       weight: 0.6
#   - model: {HF_USERNAME}/DRISHTI-Reasoning-14B
#     parameters:
#       weight: 0.4
# merge_method: slerp   # best for merging same-size models
# base_model: Qwen/Qwen2.5-14B-Instruct
# dtype: float16
# """
# with open("merge_config.yaml", "w") as f:
#     f.write(MERGE_CONFIG)
#
# !mergekit-yaml merge_config.yaml ./drishti-merged --cuda --copy-tokenizer
#
# # Upload merged model
# from huggingface_hub import HfApi
# api = HfApi()
# api.create_repo(f"{HF_USERNAME}/DRISHTI-v1-Merged-14B", exist_ok=True)
# api.upload_folder(
#     folder_path="./drishti-merged",
#     repo_id=f"{HF_USERNAME}/DRISHTI-v1-Merged-14B",
#     repo_type="model"
# )
# print(f"✅ Merged model at: huggingface.co/{HF_USERNAME}/DRISHTI-v1-Merged-14B")

print("""
╔══════════════════════════════════════════════════════════╗
║         DRISHTI Fine-Tuning Sequence                     ║
╠══════════════════════════════════════════════════════════╣
║  Step 1: Run for TRAINING_TARGET = "general"             ║
║          → Uploads: DRISHTI-General-14B                  ║
║                                                          ║
║  Step 2: Run for TRAINING_TARGET = "coding"              ║
║          → Uploads: DRISHTI-Coder-14B                   ║
║                                                          ║
║  Step 3: Run for TRAINING_TARGET = "reasoning"           ║
║          → Uploads: DRISHTI-Reasoning-14B                ║
║                                                          ║
║  Step 4: Run Cell 10 to MERGE General + Reasoning        ║
║          → Creates: DRISHTI-v1-Merged-14B                ║
║          (This is your unique, strongest model!)         ║
║                                                          ║
║  After each upload, update backend/models/config.py:     ║
║    HF_MODELS["general"] = "red1-for-hek/DRISHTI-..."    ║
╚══════════════════════════════════════════════════════════╝

Kaggle Settings needed:
  - Accelerator: GPU T4 x2  (Settings panel, right side)
  - Internet: ON            (needed to download models)
  - Persistence: Files      (saves between sessions)
""")
