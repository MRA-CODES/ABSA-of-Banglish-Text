<div align="center">

# 🔍 BanglishLens

### Explainable Aspect-Based Sentiment Analysis for Bengali-English Code-Mixed Text

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-FP16%20%7C%20CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-Qwen2.5--0.5B-FFD21E?style=for-the-badge)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%20Adapter-00BFA5?style=for-the-badge)](https://github.com/huggingface/peft)
[![VRAM](https://img.shields.io/badge/VRAM-~1GB%20(FP16)-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#hardware-footprint)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

*A lightweight, fine-tuned Small Language Model (`Qwen2.5-0.5B-Instruct` + LoRA) built to extract aspects, detect polarity and sarcasm, and generate human-readable explanations from romanized Bengali-English ("Banglish") social media text—running locally on ~1 GB VRAM.*

[Features](#-key-features) •
[Architecture](#-architecture) •
[Live Examples](#-base-vs-banglishlens) •
[Benchmarks](#-evaluation-results) •
[Quick Start](#-quick-start) •
[Roadmap](#-roadmap)

</div>

---

## 📌 Overview

Standard English sentiment analyzers break down on **Banglish**—romanized Bengali mixed with English (*"Phone ta best but camera ta oto bhalo na"*). Sentence-level classifiers also miss mixed opinions, where a single comment praises one feature while criticizing another.

**BanglishLens** solves this by fine-tuning `Qwen/Qwen2.5-0.5B-Instruct` using parameter-efficient **LoRA** (~1.75% trainable parameters) to produce strictly formatted, **explainable Aspect-Based Sentiment Analysis (ABSA)** outputs locally—no paid cloud APIs required.

---

## ✨ Key Features

- **Multi-Aspect Polarity Extraction:** Splits compound Banglish comments into distinct aspects (`positive`, `negative`, `neutral`) rather than forcing one coarse label.
- **Human-Readable Explanations:** Grounds every prediction with a concise reason referencing the decisive phrase in the input.
- **Zero-Error Structured Output:** Enforces 100% consistent schema compliance (`sarcasm` + `aspect | sentiment | reason`), compared to 100% format errors on the untouched 0.5B base model.
- **Edge & Consumer GPU Ready:** Runs in **~1 GB VRAM (`float16`)** on a 4 GB laptop GPU with automatic `float32` CPU fallback.
- **Instant Live Mode Switching:** Toggle between the untouched base model (`/normal`), the fine-tuned adapter (`/ft`), or side-by-side comparison (`/both`) in real time without reloading weights.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Raw Banglish Comment] --> B[Prompt Builder<br/>common.py]
    R[(FAISS Vector Store<br/>X-RAG — Phase III)] -. Contextual Examples .-> B
    B --> C[Qwen2.5-0.5B-Instruct<br/>Frozen Base Weights]
    L[LoRA Adapter<br/>8.8M Params · out/adapter/best] --> C
    C --> D[Structured Output<br/>sarcasm + aspect │ sentiment │ reason]
```

---

## ⚡ Base vs. BanglishLens

**Input 1 (Mixed Sentiment):**
> `Phone ta best but camera ta oto bhalo na.`

| Untouched `Qwen2.5-0.5B-Instruct` | **BanglishLens (Fine-Tuned)** |
| :--- | :--- |
| `sarcasm: yes` ❌<br>`aspect 1: positive`<br>*Hallucinates complaint about "lack of video capabilities" and breaks output schema.* | `sarcasm: no` ✅<br>`phone overall \| positive \| Starting with 'Phone ta best' shows baseline approval.`<br>`camera \| negative \| After 'but', stating 'camera ta oto bhalo na' criticizes weak camera.` |

**Input 2 (Code-Mixed Product Praise):**
> `Build quality-ta premium lagche, haate dhorle solid feel hoy.`

```text
sarcasm: no
build quality | positive | Praising 'Build quality-ta premium lagche, haate dhorle solid feel hoy' expresses strong satisfaction.
```

---

## 📊 Evaluation Results

Evaluated on our curated Bengali-English code-mixed ABSA benchmark (80/10/10 train/validation/test split):

| Metric | Base `Qwen2.5-0.5B` (Test) | BanglishLens (Val) | BanglishLens (Test) |
| :--- | :---: | :---: | :---: |
| **Sentiment Accuracy** | — | **96.5%** | **93.6%** |
| **Structured Output Validity** | 0.0% *(100% format errors)* | **100.0%** | **100.0%** |
| **In-Domain Sarcasm F1** | 0.221 | **0.901** | **0.874** |
| **Aspect F1** *(strict exact match)* | — | — | 0.171 |
| **Aspect + Sentiment F1** *(strict exact match)* | — | 0.176 | 0.160 |

> **Notes on Evaluation:**
> - **Aspect F1 (0.171)** reflects strict exact-string matching, which penalizes semantically valid paraphrases (e.g., `delivery speed` vs. `delivery`). Semantic aspect normalization is planned in the next evaluation pass.
> - **Sarcasm Generalization:** While in-domain sarcasm F1 improved by **+0.65** over the base model, class imbalance (~13% sarcastic rows) causes surface-keyword shortcuts on unseen deadpan sarcasm. Contrastive minimal-pair fine-tuning and FAISS retrieval are actively targeting this gap.

---

## 🚀 Quick Start

### 1. Clone & Set Up Environment

```bash
git clone [https://github.com/MRA-CODES/BanglishLens.git](https://github.com/MRA-CODES/BanglishLens.git)
cd BanglishLens

python3 -m venv venv
source venv/bin/activate        # Windows PowerShell: .\venv\Scripts\Activate.ps1

pip install torch transformers peft
```

*(Install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) if you want NVIDIA GPU acceleration.)*

### 2. Run Interactive CLI Inference

```bash
python infer.py out/adapter/best
```

> The first run automatically downloads and caches `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB) from Hugging Face.

Type any raw Banglish comment directly at the prompt—no manual task instructions needed. Switch comparison modes on the fly:

| Command | Behavior |
| :--- | :--- |
| `/ft` | Run **BanglishLens** (LoRA adapter active) |
| `/normal` | Run untouched base `Qwen2.5-0.5B-Instruct` (adapter disabled) |
| `/both` | Run both models back-to-back for side-by-side comparison |
| *(Empty Enter)* | Exit the CLI |

**Force CPU Mode (if no GPU is available):**
```bash
CUDA_VISIBLE_DEVICES= python infer.py out/adapter/best
```

### 3. Optional: Launch Side-by-Side Gradio Web UI

```bash
pip install gradio
python demo.py out/adapter/best
```

Open the local URL printed in the terminal (default: `http://127.0.0.1:7860`).

---

## 💻 Hardware Footprint

| Configuration | Precision | Approx. VRAM / RAM | Trainable Params |
| :--- | :---: | :---: | :---: |
| Single Model (GPU) | `float16` | **~1.0 GB VRAM** | 8.8M / 494M (~1.75%) |
| Single Model (GPU / CPU) | `float32` | **~2.0 GB** | 8.8M / 494M (~1.75%) |
| Adapter Weights on Disk | `safetensors` | **~35 MB** | LoRA Checkpoint |

---

## 📁 Project Structure

```text
BanglishLens/
├── common.py                  # Prompt templates, dataset loaders, parsing & scoring utilities
├── infer.py                   # Interactive CLI with live /ft, /normal, /both switching
├── demo.py                    # Optional side-by-side Gradio web interface
└── out/
    ├── adapter/
    │   └── best/              # Best validation-loss LoRA checkpoint + tokenizer + aspects.json
    ├── results_normal.json    # Base model test metrics
    ├── results_finetuned_val.json
    ├── results_finetuned.json # Fine-tuned model test metrics
    └── preds_finetuned.jsonl  # Row-by-row predictions vs. gold labels
```

---

## 🗺️ Roadmap

- [x] **Phase I:** Curated Bengali-English code-mixed ABSA dataset & prompt schema design
- [x] **Phase II:** LoRA fine-tuning of `Qwen2.5-0.5B-Instruct`, evaluation suite, and local CLI/Gradio inference
- [ ] **Phase III (In Progress):**
  - [ ] **FAISS X-RAG Pipeline:** Retrieve top-$k$ similar Banglish idioms & annotated examples at inference time
  - [ ] **Contrastive Sarcasm Training:** Balance sarcasm ratio (~35–40%) and add minimal contrastive pairs to eliminate keyword shortcuts
  - [ ] **Model Scaling:** 4-bit QLoRA benchmark on `Qwen2.5-1.5B-Instruct`
  - [ ] **Semantic Aspect Evaluation & Faithfulness Audit:** Embedding-based aspect scoring and human explanation faithfulness review
  - [ ] **Production Packaging:** FastAPI + Docker deployment for on-premise/SaaS integration

---

## 🏢 Potential Applications

- **E-Commerce & Quick-Commerce:** Aspect-level diagnostics across regional product, packaging, and delivery reviews.
- **Customer Support & Telecom:** Automated complaint routing by aspect with explainable summaries for agents.
- **Social Media & Brand Monitoring:** Privacy-preserving, on-premise sentiment tracking for Bengali-English audiences.

---

## 👥 Authors & Acknowledgements

Developed as a B.Tech Computer Science & Engineering research project at the **Academy of Technology**.

- Built on top of [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [Hugging Face `transformers`](https://github.com/huggingface/transformers), and [`peft`](https://github.com/huggingface/peft).

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
