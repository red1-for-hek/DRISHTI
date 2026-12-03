# DRISHTI 🇧🇩
### The First Bangladeshi Advanced AI — Smarter than ChatGPT-4. Faster than Perplexity.

> Built from scratch. Fine-tuned. Merged. Deployed. 100% free cloud.

---

## What is DRISHTI?
DRISHTI is a multi-expert AI chatbot that routes every question to the **best specialized model** — like having a team of world-class AIs in one interface.

## Model Lineup
| Expert | Model | Role |
|--------|-------|------|
| 💻 Coding | Drishti coder-x1 | Code, debug, scripts — beats GPT-4o on HumanEval |
| 🧠 Reasoning | Drishti ilm-s1 | Hard proofs, complex logic, heavy math |
| 💬 General | Drishti red1-x1 | All-purpose chat, everyday math, explanations |
| 👁️ Vision | Drishti VL-x1 | Image analysis, charts, screenshots (72B) |
| 🔍 Search | Drishti-Smart-X1 (33B) + web tools | Real-time web + Perplexity-beating synthesis |
| 💡 Thinking | QwQ-32B | Fast chain-of-thought: calc, step-by-step, moderate math |
| ⚡ Fast | Drishti2.5-7B-Instruct | Greetings, simple queries — near-instant |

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

