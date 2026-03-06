# DRISHTI 🇧🇩
### The First Bangladeshi Advanced AI — Smarter than ChatGPT. Faster than Perplexity.

> Built from scratch. Fine-tuned. Merged. Deployed. 100% free cloud.

---

## What is DRISHTI?
DRISHTI is a multi-expert AI chatbot that routes every question to the **best specialized model** — like having a team of world-class AIs in one interface.

## Model Lineup
| Expert | Model | Why it's the best |
|--------|-------|------------------|
| Coding | Qwen2.5-Coder-32B | Beats GPT-4o on HumanEval (92.7%) |
| Reasoning | DeepSeek-R1-Distill-Qwen-32B | Beats o1-mini on AIME 2024 |
| General Chat | Qwen2.5-32B-Instruct | Top-tier general intelligence |
| Math | Qwen2.5-Math-7B | 91.6% on MATH benchmark |
| Vision | Llama-3.2-11B-Vision | Multimodal understanding |
| Search | Llama-3.3-70B + web tools | Perplexity-level web search |
| Fast/Fallback | DeepSeek-R1-Distill-14B | Lightning fast reasoning |

## Tech Stack
- **Backend**: Python FastAPI + WebSockets (streaming)
- **Frontend**: Next.js + Tailwind CSS
- **Inference**: Ollama / llama.cpp on Kaggle/Colab (no API keys)
- **Search**: Custom web search (no paid APIs)
- **Fine-tuning**: QLoRA + PEFT + TRL
- **Model Merging**: mergekit
- **Model Storage**: HuggingFace Hub
- **Frontend Deploy**: Vercel
- **Backend Deploy**: HuggingFace Spaces

## Project Structure
```
DRISHTI/
├── backend/          # FastAPI backend
│   ├── models/       # Model configs & loaders
│   ├── router/       # Intelligent question router
│   └── search/       # Custom web search engine
├── notebooks/        # Kaggle/Colab notebooks
│   ├── 01_model_testing.ipynb
│   ├── 02_finetune_qlora.ipynb
│   └── 03_merge_models.ipynb
├── frontend/         # Next.js web UI (built last)
├── data/training/    # Fine-tuning datasets
└── scripts/          # Setup & utility scripts
```

## Build Phases
1. ✅ Project structure setup
2. ⬜ Account setup (HuggingFace + Kaggle + Vercel)
3. ⬜ Model testing on Kaggle
4. ⬜ Fine-tuning with QLoRA
5. ⬜ Model merging with mergekit
6. ⬜ Upload fine-tuned models to HuggingFace
7. ⬜ Backend: Router brain + FastAPI
8. ⬜ Search system (Perplexity-beater)
9. ⬜ Frontend: Professional chat UI
10. ⬜ Deploy: Vercel + HuggingFace Spaces

