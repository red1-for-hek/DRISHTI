# DRISHTI - Phase 4: Model Merging with mergekit
# Merge your fine-tuned DRISHTI adapter with a powerful base model
# Creates a unique model that is YOURS

# ============================================================
# CELL 1: Install mergekit
# ============================================================
# !pip install mergekit -q

# ============================================================
# CELL 2: Login to HuggingFace
# ============================================================
# from huggingface_hub import login
# login(token="YOUR_HUGGINGFACE_WRITE_TOKEN")

# ============================================================
# CELL 3: Define merge config (TIES merge - best method)
# ============================================================
# MERGE_CONFIG = """
# models:
#   - model: Qwen/Qwen2.5-14B-Instruct
#     parameters:
#       weight: 0.5
#   - model: deepseek-ai/DeepSeek-R1-Distill-Qwen-14B  
#     parameters:
#       weight: 0.3
#   - model: YOUR_HF_USERNAME/DRISHTI-Chat-14B   # your fine-tuned model
#     parameters:
#       weight: 0.2
# merge_method: ties
# base_model: Qwen/Qwen2.5-14B-Instruct
# parameters:
#   normalize: true
#   int8_mask: true
# dtype: float16
# """
# 
# with open("merge_config.yaml", "w") as f:
#     f.write(MERGE_CONFIG)

# ============================================================
# CELL 4: Run merge
# ============================================================
# !mergekit-yaml merge_config.yaml ./drishti-merged --cuda --copy-tokenizer

# ============================================================
# CELL 5: Push merged model to HuggingFace
# ============================================================
# from huggingface_hub import HfApi
# api = HfApi()
# 
# YOUR_HF_USERNAME = "your-hf-username"
# MERGED_MODEL_NAME = "DRISHTI-v1-14B"
# 
# api.create_repo(f"{YOUR_HF_USERNAME}/{MERGED_MODEL_NAME}", private=False)
# api.upload_folder(
#     folder_path="./drishti-merged",
#     repo_id=f"{YOUR_HF_USERNAME}/{MERGED_MODEL_NAME}",
#     repo_type="model"
# )
# print(f"Merged model at: huggingface.co/{YOUR_HF_USERNAME}/{MERGED_MODEL_NAME}")

print("""
MERGING INSTRUCTIONS:
=====================
Merging combines the best of multiple models into ONE unique model.
Example: Merge Qwen2.5 + DeepSeek-R1 + your DRISHTI fine-tune
= A model smarter than any individual model!

Methods:
  - TIES merge: Best for combining different-capability models
  - SLERP: Best for merging two similar models
  - Linear: Simplest, good for small differences

Run AFTER completing Phase 3 (fine-tuning)
""")
