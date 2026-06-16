# Medical VLM & Embedding Benchmark Suite

Standalone performance benchmarking for all four models in the medical diagnostic system.
Produces **CSV tables + a Markdown summary** ready for copy-paste into Word or LaTeX.

## Models Evaluated

| # | Model | Type |
|---|-------|------|
| 1 | `microsoft/llava-med-v1.5-mistral-7b` | Generative VLM |
| 2 | `google/medgemma-4b-it` | Generative VLM |
| 3 | `med-flamingo/med-flamingo` | Generative VLM |
| 4 | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | Embedding model |

## Metrics Collected

### VLMs
| Category | Metrics |
|----------|---------|
| Output Quality | BLEU-1, BLEU-2, BLEU-4, ROUGE-1, ROUGE-2, ROUGE-L |
| Report Completeness | Section completeness score (0–1), word count, clinical keyword hit rate |
| System | Model load time (s), peak RAM (MB), inference latency (mean/std/p50/p95 ms), tokens/sec |

### BiomedCLIP
| Category | Metrics |
|----------|---------|
| Classification | Top-1 accuracy, Top-3 accuracy, Macro F1-score |
| Similarity | Mean cosine similarity (correct vs incorrect), cosine gap |
| System | Load time (s), peak RAM (MB), encoding latency (ms), throughput (queries/sec) |

---

## Setup

### 1. Install dependencies
```bash
cd /home/intel/Project/medical-diagnostic-system
source .venv/bin/activate
pip install -r benchmarks/requirements.txt
```

### 2. Configure dataset paths (optional)
Edit `benchmarks/config.py` or set environment variables:

```bash
export MIMIC_CXR_DIR=/path/to/mimic-cxr          # PhysioNet download
export MIMIC_CXR_REPORTS_DIR=/path/to/reports     # Radiology report .txt files
export ISIC_DIR=/path/to/isic                      # ISIC Archive download
export KAGGLE_SYMPTOM_CSV=/path/to/symptoms.csv    # Kaggle CSV
export HF_TOKEN=hf_...                             # HuggingFace token
```

> **Without real datasets:** The scripts include built-in synthetic/sample data.
> You can run the full benchmark without downloading anything — scores on synthetic
> data will be lower than on real clinical data.

---

## Running the Benchmarks

### Full benchmark (all models, all datasets)
```bash
cd /home/intel/Project/medical-diagnostic-system
source .venv/bin/activate

python -m benchmarks.run_all --n-images 20 --n-queries 100
```

### Quick test run (synthetic data, 5 images, 50 queries)
```bash
python -m benchmarks.run_all --n-images 5 --n-queries 50
```

### Individual benchmarks
```bash
# VLMs only (all 3 models)
python -m benchmarks.run_vlm_benchmark --n-images 20

# Single VLM model
python -m benchmarks.run_vlm_benchmark --models medgemma --n-images 20

# BiomedCLIP embedding only
python -m benchmarks.run_embedding_benchmark --n-queries 100
```

### Skip slow models
```bash
# Run only MedGemma + BiomedCLIP
python -m benchmarks.run_all --vlm-models medgemma --n-images 20 --n-queries 100

# Skip VLMs, run only embedding benchmark
python -m benchmarks.run_all --skip-vlm --n-queries 200
```

---

## Output Files

All results are saved to `benchmarks/results/`:

| File | Contents |
|------|----------|
| `vlm_system_perf.csv` | Per-model: load time, RAM, latency stats, throughput |
| `vlm_text_quality.csv` | Per-image: BLEU, ROUGE, completeness, keyword scores |
| `embedding_system_perf.csv` | BiomedCLIP: system perf + aggregated accuracy |
| `embedding_accuracy.csv` | Per-query: predicted vs true disease, cosine similarity |
| `summary.md` | LaTeX-ready Markdown tables (copy directly into paper) |

---

## Dataset Setup Instructions

See [`data/README.md`](data/README.md) for step-by-step download instructions.

---

## Notes for Research Paper

- **LLaVA-Med** uses `llava_mistral` architecture not natively supported by HuggingFace
  `transformers`. It loads but produces garbled output → low BLEU/ROUGE scores.
  This is itself a **key finding**: model card claims HF compatibility but custom
  architecture requires the original `haotian-liu/LLaVA` codebase.

- **Med-Flamingo** falls back to LLaVA-Med when `open_flamingo` is not installed.
  Results are labelled accordingly in the CSV (`model_id` column).

- **MedGemma** is the only VLM that runs natively via standard HF `transformers`
  and produces coherent structured medical reports.

- **BiomedCLIP** operates as a zero-shot retrieval model: symptom text is embedded
  and ranked against disease description embeddings by cosine similarity.
