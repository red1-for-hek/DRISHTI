# DRISHTI - Phase 2: Model Testing on Kaggle
# Run this notebook on Kaggle with 2x T4 GPU (32GB total VRAM)
# NO API KEYS NEEDED

# ============================================================
# CELL 1: Install Ollama on Kaggle
# ============================================================
# !curl -fsSL https://ollama.com/install.sh | sh

# ============================================================
# CELL 2: Start Ollama server in background
# ============================================================
# import subprocess, time
# subprocess.Popen(["ollama", "serve"])
# time.sleep(3)
# print("Ollama server started!")

# ============================================================
# CELL 3: Pull your chosen model (pick ONE to test first)
# ============================================================
# Models that fit in Kaggle 2xT4 (32GB):
# - qwen2.5-coder:32b    (18GB) ← BEST for coding
# - deepseek-r1:32b      (18GB) ← BEST for reasoning  
# - qwen2.5:32b          (18GB) ← BEST for general chat
#
# Models that fit in Colab T4 (16GB):
# - deepseek-r1:14b      (8GB)
# - qwen2.5-coder:14b    (8GB)
# - qwen2.5-math:7b      (4GB)

# !ollama pull qwen2.5-coder:32b

# ============================================================
# CELL 4: Install ngrok to expose Ollama to the internet
# ============================================================
# !pip install pyngrok -q
# from pyngrok import ngrok
# 
# # Sign up FREE at ngrok.com, get your authtoken
# !ngrok authtoken YOUR_NGROK_TOKEN_HERE
#
# # Create tunnel to Ollama
# tunnel = ngrok.connect(11434, "http")
# OLLAMA_PUBLIC_URL = tunnel.public_url
# print(f"Your Ollama URL: {OLLAMA_PUBLIC_URL}")
# print("COPY THIS URL - paste it into DRISHTI backend!")

# ============================================================
# CELL 5: Test model directly
# ============================================================
# import requests
# 
# response = requests.post(f"http://localhost:11434/api/chat", json={
#     "model": "qwen2.5-coder:32b",
#     "messages": [{"role": "user", "content": "Write a Python function to sort a list"}],
#     "stream": False
# })
# print(response.json()["message"]["content"])

# ============================================================
# CELL 6: Benchmark test
# ============================================================
# TEST_PROMPTS = {
#     "coding": "Write a Python implementation of a binary search tree with insert, delete, and search operations",
#     "reasoning": "If a train travels 120km in 1.5 hours, and then 80km in 45 minutes, what is the average speed?",
#     "general": "Explain quantum entanglement in simple terms that a 10-year-old can understand",
# }
#
# for task, prompt in TEST_PROMPTS.items():
#     print(f"\n{'='*50}")
#     print(f"TASK: {task}")
#     print(f"PROMPT: {prompt[:80]}...")
#     response = requests.post("http://localhost:11434/api/chat", json={
#         "model": "qwen2.5-coder:32b",
#         "messages": [{"role": "user", "content": prompt}],
#         "stream": False
#     })
#     print(f"RESPONSE:\n{response.json()['message']['content'][:500]}...")

print("""
INSTRUCTIONS:
=============
1. Go to kaggle.com → New Notebook
2. Enable GPU: Settings → Accelerator → GPU T4 x2
3. Run cells ONE BY ONE (uncomment first)
4. Get your ngrok URL from Cell 4
5. Paste that URL into DRISHTI backend

Models to test in order:
  → First: deepseek-r1:14b  (fastest to download, fits everywhere)
  → Then:  qwen2.5-coder:32b (needs Kaggle 2xT4)
  → Then:  deepseek-r1:32b   (needs Kaggle 2xT4)
""")
