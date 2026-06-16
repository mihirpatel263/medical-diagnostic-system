# Dataset Setup Instructions

This directory holds your local dataset files. Nothing is included here due to
licensing restrictions. Follow the steps below to download each dataset.

---

## 1. MIMIC-CXR (Chest X-ray Images + Reports)

**URL:** https://physionet.org/content/mimic-cxr/  
**Used for:** VLM quality benchmarking (BLEU/ROUGE vs reference reports)  
**Size:** ~5 GB (JPEG subset), ~400 MB (reports only)

### Steps
1. Create a free PhysioNet account at https://physionet.org/register/
2. Complete the CITI "Data or Specimens Only Research" training
3. Sign the data use agreement on the MIMIC-CXR page
4. Download using `wget` (requires PhysioNet credentials):

```bash
# Download the JPEG image subset (~5 GB)
wget -r -N -c -np \
  --user YOUR_PHYSIONET_USERNAME --password YOUR_PASSWORD \
  https://physionet.org/files/mimic-cxr-jpg/2.0.0/

# Download the radiology reports
wget -r -N -c -np \
  --user YOUR_PHYSIONET_USERNAME --password YOUR_PASSWORD \
  https://physionet.org/files/mimic-cxr/2.0.0/
```

5. Set in `benchmarks/config.py` or as environment variables:

```bash
export MIMIC_CXR_DIR=/path/to/mimic-cxr-jpg/2.0.0
export MIMIC_CXR_REPORTS_DIR=/path/to/mimic-cxr/2.0.0/files
```

---

## 2. ISIC Archive (Dermatology Images)

**URL:** https://www.isic-archive.com/  
**Used for:** VLM benchmarking on dermatology modality  
**Size:** Variable (50–1000 images recommended)

### Steps
1. Go to https://www.isic-archive.com/ → **Download** section
2. Select a dataset (e.g., ISIC 2019 Training Data)
3. Download images and metadata CSV

OR use the ISIC API:
```bash
pip install isic-cli
isic image download --search "diagnosis:melanoma" --limit 100 --dest ./data/isic/images/
```

4. Place files in this structure:
```
data/isic/
    images/
        ISIC_0024306.jpg
        ...
    metadata.csv   (columns: isic_id, diagnosis)
```

5. Set:
```bash
export ISIC_DIR=/home/intel/Project/medical-diagnostic-system/benchmarks/data/isic
```

---

## 3. Kaggle Symptom-Disease Dataset

**URL:** https://www.kaggle.com/datasets/kundanbedmutha/healthcare-symptomsdisease-classification-dataset  
**Used for:** BiomedCLIP classification accuracy  
**Size:** ~1 MB CSV

### Steps

**Option A — Kaggle CLI:**
```bash
pip install kaggle
# Place your kaggle.json API token at ~/.kaggle/kaggle.json
kaggle datasets download -d kundanbedmutha/healthcare-symptomsdisease-classification-dataset
unzip healthcare-symptomsdisease-classification-dataset.zip -d ./data/
```

**Option B — Manual download:**
1. Sign in to https://www.kaggle.com/
2. Go to the dataset URL above → **Download**
3. Extract the CSV file

4. Set:
```bash
export KAGGLE_SYMPTOM_CSV=/path/to/symptom_disease.csv
```

---

## Running without real datasets

All three scripts include **built-in fallback data**:
- MIMIC-CXR → 10 synthetic chest X-ray reference reports + generated images
- ISIC → 10 synthetic dermatology label/image pairs
- Kaggle → 50 built-in symptom-disease pairs covering 25 diseases

```bash
# This works immediately — no downloads needed
python -m benchmarks.run_all --n-images 5 --n-queries 50
```

> ⚠️ BLEU/ROUGE scores on synthetic data will be artificially low. For
> publication-quality results, use the real MIMIC-CXR reference reports.
