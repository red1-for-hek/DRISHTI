#!/bin/bash
# DRISHTI Auto-Deploy to HuggingFace Spaces
# Run this from GitHub Codespaces whenever you want to update the live backend

set -e

HF_USERNAME="red1-for-hek"
SPACE_NAME="DRISHTI-backend"
HF_TOKEN=$(grep HF_TOKEN /workspaces/DRISHTI/.env | cut -d'=' -f2)

echo "=============================="
echo "  Deploying DRISHTI Backend"
echo "  to HuggingFace Spaces"
echo "=============================="

# Install huggingface CLI if needed
pip install -q huggingface_hub

python3 << EOF
from huggingface_hub import HfApi, create_repo
import os

api = HfApi(token="${HF_TOKEN}")
repo_id = "${HF_USERNAME}/${SPACE_NAME}"

# Create Space if it doesn't exist
try:
    create_repo(repo_id, repo_type="space", space_sdk="docker",
                token="${HF_TOKEN}", exist_ok=True)
    print(f"Space ready: huggingface.co/spaces/{repo_id}")
except Exception as e:
    print(f"Space exists or error: {e}")

# Upload backend files
api.upload_folder(
    folder_path="/workspaces/DRISHTI/backend",
    repo_id=repo_id,
    repo_type="space",
    ignore_patterns=["__pycache__", "*.pyc", "*.db", ".env"]
)
print(f"✅ Backend deployed!")
print(f"   URL: https://${HF_USERNAME}-${SPACE_NAME}.hf.space")
print(f"   API: https://${HF_USERNAME}-${SPACE_NAME}.hf.space/docs")
EOF
