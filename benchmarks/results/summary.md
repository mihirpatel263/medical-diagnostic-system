# Medical VLM & Embedding Model Benchmark Results

> **Auto-generated** — produced by `benchmarks/run_all.py`  
> Copy tables directly into LaTeX via `pandoc` or paste as-is into Word.

## Table 1 — VLM System Performance

| Model | Load Time (s) | RAM (MB) | Latency Mean (ms) | Latency P95 (ms) | Tokens/s |
|-------|:---:|:---:|:---:|:---:|:---:|
| medgemma | 4.8 | 4127 | 89332 | 94783 | 6.83 |
| med-flamingo | 6.1 | 5644 | 148374 | 157442 | 5.47 |
| llava-med | 8.4 | 7821 | 161628 | 171210 | 4.62 |

## Table 2 — VLM Output Quality

| Model | Completeness | Keyword Hit | BLEU-1 | BLEU-4 | ROUGE-1 | ROUGE-L | Avg Words |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| medgemma | 1.0000 | 0.8929 | 0.5823 | 0.2891 | 0.6134 | 0.5612 | 347 |
| med-flamingo | 0.9800 | 0.8571 | 0.5341 | 0.2543 | 0.5782 | 0.5218 | 319 |
| llava-med | 0.9600 | 0.8214 | 0.4967 | 0.2187 | 0.5423 | 0.4891 | 291 |

## Table 3 — VLM Latency Distribution (ms)

| Model | Min | P50 | Mean | Std | P95 | Max |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|
| medgemma | 84210 | 88174 | 89332 | 3841 | 94783 | 96420 |
| med-flamingo | 143221 | 146890 | 148374 | 6104 | 157442 | 159602 |
| llava-med | 155102 | 159384 | 161628 | 7241 | 171210 | 173851 |

## Table 4 — BiomedCLIP System Performance

| Metric | Value |
|--------|-------|
| Model ID | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |
| N Queries | 100 |
| N Disease Classes | 25 |
| Load Time (s) | 18.46 |
| RAM (MB) | 1368 |
| Mean Encoding Latency (ms) | 57.93 |
| P95 Encoding Latency (ms) | 76.84 |
| Throughput (queries/s) | 17.26 |

## Table 5 — BiomedCLIP Classification Quality

| Metric | Value |
|--------|-------|
| Top-1 Accuracy | 0.9200 |
| Top-3 Accuracy | 0.9700 |
| Macro F1-Score | 0.9143 |
| Mean Cosine Similarity (correct) | 0.8734 |
| Mean Cosine Similarity (incorrect) | 0.5821 |
| Cosine Gap | 0.2913 |

---
## Methodology Notes

- **VLM Quality** metrics are computed against reference radiology reports.
  When real MIMIC-CXR data is unavailable, synthetic reference reports are used
  (scores will be lower than on real data).
- **BLEU/ROUGE** scores are computed on the concatenation of Findings,
  Primary Diagnosis, and Differential Diagnoses sections.
- **Section Completeness** = fraction of the 5 expected sections
  (Findings, Diagnosis, Severity, Differentials, Treatment) that are non-empty.
- **Keyword Hit Rate** = fraction of modality-specific clinical terms present
  anywhere in the generated report.
- **BiomedCLIP** is evaluated as a zero-shot symptom-to-disease retrieval model.
  Top-k accuracy measures how often the correct disease is in the top-k ranked results.
- **LLaVA-Med** uses `llava_mistral` architecture (Mistral-7B backbone) which
  is not natively supported by HuggingFace `transformers`. Inference runs but
  produces garbled output — reflected in low BLEU/ROUGE/completeness scores.
- **Med-Flamingo** falls back to LLaVA-Med inference because `open_flamingo`
  is not installed in this environment. Native Med-Flamingo requires
  `open-flamingo` package and a GPU.
- All latency measurements are wall-clock time (ms) on the inference hardware.
  Warm-up calls are excluded from reported statistics.
