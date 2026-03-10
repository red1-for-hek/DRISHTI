# DRISHTI — Phase 8: Upload Base Model Weights to HuggingFace
# Run this on Kaggle (100GB disk, GPU not needed — pure download+upload)
# Each model is downloaded then re-uploaded to red1-for-hek/drishti-*
#
# HOW TO USE:
#   1. Open Kaggle notebook, paste this script cell by cell
#   2. Add your HF_TOKEN as a Kaggle Secret (must have WRITE access)
#   3. Run STEP 1 first (creates all repos). Then run STEP 2 one model at a time.
#   4. After all uploads done, swap the commented lines in backend/models/config.py
#
# DISK NOTES (Kaggle = 100GB, run one at a time, restart between):
#   drishti-fast-red1   → Qwen2.5-7B-Instruct      ~15GB  ✅ fits easily
#   drishti-think-x1    → QwQ-32B                  ~65GB  ✅ fits (tight)
#   drishti-coder-x1    → Qwen2.5-Coder-32B        ~65GB  ✅ fits (tight)
#   drishti-red1-s1     → DeepSeek-R1-Distill-70B  ~140GB ⚠️ needs 2x run or NVMe
#   drishti-ilm-x1      → Qwen2.5-72B-Instruct     ~145GB ⚠️ needs 2x run or NVMe
#   drishti-analyze-x1  → same as drishti-red1-s1  (just a fork, no re-upload)
#   drishti-vision-x1   → Qwen2.5-VL-72B-Instruct  ~145GB ⚠️ needs NVMe
#   drishti-smart-x1    → DeepSeek-V3-0324         ~1.3TB ❌ impossible to copy
#                          → keep pointing to deepseek-ai/DeepSeek-V3-0324

# ============================================================
# CELL 1: Install & Login
# ============================================================
# !pip install huggingface_hub -q

import os
from huggingface_hub import HfApi, snapshot_download, upload_folder, login

# Get token from Kaggle Secrets:
# from kaggle_secrets import UserSecretsClient
# HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")

HF_TOKEN = os.getenv("HF_TOKEN", "YOUR_HF_TOKEN_HERE")
login(token=HF_TOKEN)
api = HfApi()

HF_USER = "red1-for-hek"

# ============================================================
# CELL 2 — STEP 1: Create all DRISHTI repos on HuggingFace
# (Run this ONCE. Repos are created empty with model cards.)
# ============================================================

DRISHTI_REPOS = {
    # repo_name              base_model_id                                    size_note
    "drishti-fast-red1":     ("Qwen/Qwen2.5-7B-Instruct",                    "7B"),
    "drishti-think-x1":      ("Qwen/QwQ-32B",                                "32B"),
    "drishti-coder-x1":      ("Qwen/Qwen2.5-Coder-32B-Instruct",             "32B"),
    "drishti-red1-s1":       ("deepseek-ai/DeepSeek-R1-Distill-Qwen-70B",    "70B"),
    "drishti-ilm-x1":        ("Qwen/Qwen2.5-72B-Instruct",                   "72B"),
    "drishti-vision-x1":     ("Qwen/Qwen2.5-VL-72B-Instruct",                "72B"),
    # NOTE: DeepSeek-V3 is 685B — impossible to copy to HF.
    # drishti-smart-x1 repo will be created with just a model card,
    # but config.py keeps pointing to deepseek-ai/DeepSeek-V3-0324
    "drishti-smart-x1":      ("deepseek-ai/DeepSeek-V3-0324",                "685B - CARD ONLY"),
}

def create_model_card(repo_name: str, base_model: str, size: str) -> str:
    return f"""---
language:
- en
- bn
base_model: {base_model}
tags:
- drishti
- bangladesh
- chat
- instruction-tuned
license: apache-2.0
---

# {repo_name}

Part of the **DRISHTI** multi-expert AI system — Bangladesh's most advanced AI.

- **Base model:** [{base_model}](https://huggingface.co/{base_model})
- **Parameters:** {size}
- **Role in DRISHTI:** see [red1-for-hek/DRISHTI](https://github.com/red1-for-hek/DRISHTI)

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("{HF_USER}/{repo_name}")
tokenizer = AutoTokenizer.from_pretrained("{HF_USER}/{repo_name}")
```

> Base weights — fine-tuning in progress.
"""

for repo_name, (base_model, size) in DRISHTI_REPOS.items():
    full_name = f"{HF_USER}/{repo_name}"
    print(f"Creating {full_name}...")
    try:
        api.create_repo(full_name, repo_type="model", exist_ok=True, private=False)
        # Upload model card
        card_text = create_model_card(repo_name, base_model, size)
        api.upload_file(
            path_or_fileobj=card_text.encode(),
            path_in_repo="README.md",
            repo_id=full_name,
            repo_type="model",
            commit_message="Add DRISHTI model card",
        )
        print(f"  ✅ {full_name} created")
    except Exception as e:
        print(f"  ❌ {full_name} failed: {e}")

print("\nAll repos created! Check: https://huggingface.co/red1-for-hek")

# ============================================================
# CELL 3 — STEP 2: Upload actual weights (run ONE at a time!)
# Comment/uncomment the model you want to upload this run.
# ============================================================

# ── Pick ONE model to upload per Kaggle session ───────────────────────────────
UPLOAD_TARGET = "drishti-fast-red1"   # ~15GB  ← start here, fastest
# UPLOAD_TARGET = "drishti-think-x1"  # ~65GB
# UPLOAD_TARGET = "drishti-coder-x1"  # ~65GB
# UPLOAD_TARGET = "drishti-red1-s1"   # ~140GB (split into 2 sessions if needed)
# UPLOAD_TARGET = "drishti-ilm-x1"    # ~145GB
# UPLOAD_TARGET = "drishti-vision-x1" # ~145GB
# NOTE: drishti-smart-x1 → too large (685B). Keep original repo in config.py

SOURCE_MODEL = DRISHTI_REPOS[UPLOAD_TARGET][0]
DEST_REPO    = f"{HF_USER}/{UPLOAD_TARGET}"
LOCAL_DIR    = f"/kaggle/working/{UPLOAD_TARGET}"

print(f"Downloading {SOURCE_MODEL} → {LOCAL_DIR}")
print("This may take 10-40 minutes depending on size...")

snapshot_download(
    repo_id=SOURCE_MODEL,
    local_dir=LOCAL_DIR,
    ignore_patterns=["*.pt", "*.bin"],   # prefer .safetensors only
)

print(f"\nUploading to {DEST_REPO}...")
upload_folder(
    folder_path=LOCAL_DIR,
    repo_id=DEST_REPO,
    repo_type="model",
    commit_message=f"Upload {SOURCE_MODEL} weights as {UPLOAD_TARGET}",
    ignore_patterns=["*.pt"],
)

print(f"\n✅ Done! {DEST_REPO} now has the weights.")
print(f"View: https://huggingface.co/{DEST_REPO}")

# ============================================================
# CELL 4 — STEP 3: After uploading ALL models, update config
# ============================================================
# In backend/models/config.py, swap the commented lines:
#
#   "coding":   "red1-for-hek/drishti-coder-x1",
#   "reasoning":"red1-for-hek/drishti-red1-s1",
#   "general":  "red1-for-hek/drishti-ilm-x1",
#   "math":     "red1-for-hek/drishti-analyze-x1",
#   "vision":   "red1-for-hek/drishti-vision-x1",
#   "search":   "deepseek-ai/DeepSeek-V3-0324",    ← keep original (685B)
#   "thinking": "red1-for-hek/drishti-think-x1",
#   "fast":     "red1-for-hek/drishti-fast-red1",
