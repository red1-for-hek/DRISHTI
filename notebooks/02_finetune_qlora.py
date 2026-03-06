# DRISHTI - Phase 3: Fine-Tuning with QLoRA
# Run on Kaggle (2xT4) or Colab Pro (A100)
# Gives DRISHTI its own personality and Bengali language understanding

# ============================================================
# CELL 1: Install dependencies
# ============================================================
# !pip install -q transformers peft trl datasets accelerate bitsandbytes

# ============================================================
# CELL 2: Login to HuggingFace (to save your fine-tuned model)
# ============================================================
# from huggingface_hub import login
# login(token="YOUR_HUGGINGFACE_WRITE_TOKEN")  # from huggingface.co/settings/tokens

# ============================================================  
# CELL 3: Load base model in 4-bit (saves VRAM)
# ============================================================
# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
# 
# BASE_MODEL = "Qwen/Qwen2.5-14B-Instruct"  # start with 14B (fits T4)
# 
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_compute_dtype=torch.float16,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_use_double_quant=True
# )
# 
# tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained(
#     BASE_MODEL,
#     quantization_config=bnb_config,
#     device_map="auto",
#     trust_remote_code=True
# )
# print("Model loaded!")

# ============================================================
# CELL 4: Prepare DRISHTI personality dataset
# ============================================================
# from datasets import Dataset
# 
# # DRISHTI personality training data
# # Add your own examples here!
# DRISHTI_DATA = [
#     {
#         "instruction": "What is your name?",
#         "response": "I am DRISHTI, the most advanced AI assistant from Bangladesh. I was created to be smarter and more helpful than any other AI."
#     },
#     {
#         "instruction": "তুমি কে?",
#         "response": "আমি দৃষ্টি (DRISHTI), বাংলাদেশের প্রথম উন্নত কৃত্রিম বুদ্ধিমত্তা। আমি আপনাকে যেকোনো বিষয়ে সাহায্য করতে পারি।"
#     },
#     {
#         "instruction": "Who made you?",
#         "response": "I was created by the DRISHTI team in Bangladesh. I am an open-source AI built to compete with and surpass global AI systems like ChatGPT and Gemini."
#     },
#     # ADD MORE EXAMPLES HERE
# ]
# 
# def format_example(example):
#     return {
#         "text": f"<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n{example['response']}<|im_end|>"
#     }
# 
# dataset = Dataset.from_list([format_example(e) for e in DRISHTI_DATA])

# ============================================================
# CELL 5: Configure LoRA
# ============================================================
# from peft import LoraConfig, get_peft_model, TaskType
# 
# lora_config = LoraConfig(
#     task_type=TaskType.CAUSAL_LM,
#     r=16,           # LoRA rank
#     lora_alpha=32,
#     target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
#     lora_dropout=0.05,
#     bias="none",
# )
# 
# model = get_peft_model(model, lora_config)
# model.print_trainable_parameters()

# ============================================================
# CELL 6: Train
# ============================================================
# from trl import SFTTrainer
# from transformers import TrainingArguments
# 
# training_args = TrainingArguments(
#     output_dir="./drishti-lora",
#     num_train_epochs=3,
#     per_device_train_batch_size=2,
#     gradient_accumulation_steps=4,
#     warmup_steps=10,
#     learning_rate=2e-4,
#     fp16=True,
#     logging_steps=10,
#     save_strategy="epoch",
#     report_to="none",
# )
# 
# trainer = SFTTrainer(
#     model=model,
#     train_dataset=dataset,
#     args=training_args,
#     dataset_text_field="text",
#     max_seq_length=2048,
# )
# 
# trainer.train()
# print("Fine-tuning complete!")

# ============================================================
# CELL 7: Save & push to HuggingFace
# ============================================================
# YOUR_HF_USERNAME = "your-huggingface-username"
# MODEL_NAME = "DRISHTI-Chat-14B"
# 
# model.push_to_hub(f"{YOUR_HF_USERNAME}/{MODEL_NAME}")
# tokenizer.push_to_hub(f"{YOUR_HF_USERNAME}/{MODEL_NAME}")
# print(f"Model saved to huggingface.co/{YOUR_HF_USERNAME}/{MODEL_NAME}")

print("""
FINE-TUNING INSTRUCTIONS:
=========================
1. Open this notebook on Kaggle/Colab
2. Enable GPU (T4 for 14B, A100 for 32B)  
3. Login to HuggingFace → get your WRITE token from huggingface.co/settings/tokens
4. Add your own training examples in CELL 4
5. Run cells in order
6. Your model will be saved to HuggingFace!

Start with Qwen2.5-14B or DeepSeek-R1-14B (fits T4 free tier)
""")
