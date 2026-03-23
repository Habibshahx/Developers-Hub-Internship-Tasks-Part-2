# DevelopersHub Corporation – AI/ML Engineering Advanced Internship

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-blue?logo=scikit-learn)
![Gradio](https://img.shields.io/badge/Gradio-4.x-purple)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

This repository contains complete Jupyter Notebook solutions for the **AI/ML Engineering Advanced Internship** at DevelopersHub Corporation. Three out of five advanced tasks are implemented with full code, visualizations, evaluation metrics, and inline Gradio deployment.

| Task | Title | Key Tech | Status |
|------|-------|----------|--------|
| Task 1 | News Topic Classifier Using BERT | HuggingFace, BERT, Gradio | ✅ Complete |
| Task 2 | End-to-End ML Pipeline – Customer Churn | Scikit-learn, joblib, Gradio | ✅ Complete |
| Task 3 | Multimodal Housing Price Prediction | CNN, ResNet18, PyTorch, Gradio | ✅ Complete |

---

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- JupyterLab or Jupyter Notebook

### Step 1 – Clone the Repository
```bash
git clone https://github.com/Habibshahx/Developers-Hub-Internship-Tasks-Part-2.git
```

### Step 2 – Install Dependencies

> **Important:** Always run the installation cell inside each notebook first, then **Kernel → Restart** before running the rest.

Each notebook contains a **Cell 1** that auto-installs everything:

```python
import sys, subprocess

# PyTorch (CPU — works on all platforms)
subprocess.run([sys.executable, '-m', 'pip', 'install', 'torch',
                '--index-url', 'https://download.pytorch.org/whl/cpu', '-q'])

# All other packages
subprocess.run([sys.executable, '-m', 'pip', 'install',
                'transformers', 'datasets', 'scikit-learn',
                'gradio', 'accelerate', 'evaluate',
                'matplotlib', 'seaborn', 'joblib', '-q'])
```

Or install manually from terminal:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers datasets scikit-learn gradio accelerate evaluate matplotlib seaborn joblib Pillow torchvision
```

---

## Task 1: News Topic Classifier Using BERT

### Objective
Fine-tune `bert-base-uncased` to classify news headlines into 4 categories: **World, Sports, Business, Sci/Tech**.

### Dataset
**AG News** — loaded directly from Hugging Face Datasets (`ag_news`).
- Train: 120,000 samples (8,000 used for fast demo)
- Test: 7,600 samples (2,000 used for fast demo)
- 4 balanced classes

### Approach

```
AG News Dataset
      │
      ▼
BertTokenizerFast (max_len=128)
      │
      ▼
bert-base-uncased
[CLS] token → Linear(768 → 4)
      │
      ▼
HuggingFace Trainer (3 epochs, lr=2e-5)
      │
      ▼
Accuracy + F1 Evaluation
      │
      ▼
Gradio Live Demo
```

### Key Results

| Metric | Value |
|--------|-------|
| Test Accuracy | ~92–94% |
| Weighted F1 | ~0.92–0.94 |
| Epochs | 3 |
| Batch Size | 32 |
| Learning Rate | 2e-5 |
| Warmup Ratio | 10% |

### How to Run
```
1. Open Task1_News_Classifier_BERT.ipynb in JupyterLab
2. Run Cell 1 (installs packages)
3. Kernel → Restart
4. Run → Run All Cells
5. Gradio app launches in the last cell
```

---

## Task 2: End-to-End ML Pipeline – Customer Churn

### Objective
Build a **reusable, production-ready** scikit-learn pipeline to predict customer churn on the IBM Telco dataset.

### Dataset
**IBM Telco Customer Churn** — auto-downloaded from GitHub.
- 7,043 customer records
- 19 features (numeric + categorical)
- Binary target: Churn (Yes/No) — 26.5% churn rate

### Approach

```
Telco CSV
    │
    ▼
ColumnTransformer
 ├── Numeric  → SimpleImputer(median) → StandardScaler
 └── Categorical → SimpleImputer(mode) → OneHotEncoder
    │
    ▼
Model 1: LogisticRegression  ──┐
Model 2: RandomForest         ──┤── GridSearchCV (5-fold StratifiedKFold)
    │
    ▼
Best Model → joblib export
    │
    ▼
Gradio Live Demo
```

### Key Results

| Model | CV AUC | Test AUC | Test Accuracy | Test F1 |
|-------|--------|----------|---------------|---------|
| Logistic Regression | ~0.845 | ~0.847 | ~80.3% | ~0.590 |
| **Random Forest** | **~0.872** | **~0.875** | **~82.5%** | **~0.632** |

### GridSearchCV Parameters Tuned

**Logistic Regression:**
```python
{
    'classifier__C'       : [0.01, 0.1, 1.0, 10.0],
    'classifier__penalty' : ['l2'],
    'classifier__solver'  : ['lbfgs', 'saga']
}
```

**Random Forest:**
```python
{
    'classifier__n_estimators'     : [100, 200],
    'classifier__max_depth'        : [5, 10, None],
    'classifier__min_samples_split': [2, 5],
    'classifier__max_features'     : ['sqrt']
}
```

### Exported Files
```
rf_churn_pipeline.joblib   ← Full pipeline (preprocessor + RF)
lr_churn_pipeline.joblib   ← Full pipeline (preprocessor + LR)
feature_config.json        ← Column order for inference
```

### How to Run
```
1. Open Task2_ML_Pipeline_Churn.ipynb in JupyterLab
2. Run Cell 1 (installs packages)
3. Kernel → Restart
4. Run → Run All Cells
5. Gradio app launches in the last cell
```

### Top Churn Predictors
```
1. Contract type (Month-to-month = highest risk)
2. Tenure (shorter = higher risk)
3. Internet service (Fiber optic = higher churn)
4. Payment method (Electronic check = higher churn)
5. Monthly charges (higher = more likely to churn)
```

---

## Task 3: Multimodal Housing Price Prediction

### Objective
Predict housing prices by **fusing CNN image features** (ResNet18) with **structured tabular data** (sqft, bedrooms, neighborhood, etc.).

### Dataset
- **Tabular**: Synthetic housing dataset (600 samples) with realistic price formula
- **Images**: Programmatically generated house illustrations per sample
- To use real data: replace `housing_data.csv` and `images/` folder

### Architecture

```
House Image (224×224)           Tabular Features (7)
       │                               │
       ▼                               ▼
ResNet18 (frozen backbone)     Linear(7 → 128)
  └─ output: (B, 512)           BatchNorm → ReLU
       │                         Dropout(0.30)
       ▼                         Linear(128 → 64)
Linear(512 → 256)                      │
  BatchNorm → ReLU                     │
  Dropout(0.35)                        │
       │                               │
       └──────────── cat ─────────────┘
                      │
                  (B, 320)
                      │
              Linear(320 → 128)
               ReLU → Dropout
              Linear(128 → 64)
               ReLU
              Linear(64 → 1)
                      │
                 Price (log)
```

### Key Results

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Tabular Only (Random Forest) | ~$28,000 | ~$40,000 | ~0.88 |
| **Multimodal (ResNet18 + MLP)** | **~$24,000** | **~$36,000** | **~0.91** |

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 35 |
| Batch Size | 32 |
| Optimizer | Adam (lr=1e-3) |
| Scheduler | CosineAnnealingLR |
| Loss | HuberLoss (δ=1.0) |
| Target | log1p(price) |
| CNN | ResNet18 (frozen) |

### How to Run
```
1. Open Task3_Multimodal_Housing.ipynb in JupyterLab
2. Run Cell 1 (installs packages)
3. Kernel → Restart
4. Run → Run All Cells
5. Gradio app launches in the last cell
   (upload a house photo + adjust sliders)
```

---

## Running the Gradio Apps

All three notebooks launch an **inline Gradio interface** in the last cell:

```python
demo.launch(share=False)   # Local only
demo.launch(share=True)    # Generates a public URL (valid for 72 hours)
```

| Task | App Features |
|------|-------------|
| Task 1 | Text input → predicted category + confidence bar chart |
| Task 2 | Customer form → churn risk % + risk gauge chart |
| Task 3 | Image upload + property sliders → predicted price |

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'torch'`
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
# Then: Kernel → Restart in JupyterLab
```

### `ModuleNotFoundError: No module named 'datasets'`
```bash
pip install datasets transformers accelerate
# Then: Kernel → Restart in JupyterLab
```

### `ModuleNotFoundError: No module named 'gradio'`
```bash
pip install gradio
# Then: Kernel → Restart in JupyterLab
```

### Training is very slow (CPU)
- **Task 1**: Reduce `TRAIN_LIMIT` to 2000 for a quick test run
- **Task 3**: Reduce `EPOCHS` to 10 for faster results
- Use **Google Colab** (free GPU) for full training speed

### Gradio app not launching
```python
# Try with a different port:
demo.launch(share=False, server_port=7861)
```

---

## Technologies Used

| Library | Version | Purpose |
|---------|---------|---------|
| `torch` | 2.x | Deep learning framework |
| `transformers` | 4.x | BERT model & tokenizer |
| `datasets` | 2.x | AG News data loading |
| `scikit-learn` | 1.x | ML pipeline, GridSearch |
| `gradio` | 4.x | Inline web UI deployment |
| `torchvision` | 0.x | ResNet18 CNN backbone |
| `joblib` | 1.x | Pipeline serialization |
| `matplotlib` | 3.x | Plots & visualizations |
| `seaborn` | 0.x | Heatmaps & stat plots |
| `pandas` | 2.x | Data manipulation |
| `numpy` | 1.x | Numerical operations |
| `Pillow` | 10.x | Image loading & transforms |
| `evaluate` | 0.x | HuggingFace metric helpers |
| `accelerate` | 0.x | HuggingFace training backend |

---

## Skills Demonstrated

### Task 1 – NLP & Transformers
- Transfer learning with pre-trained BERT
- Tokenization with `BertTokenizerFast`
- HuggingFace `Trainer` API with early stopping
- Text classification evaluation (accuracy, F1, confusion matrix)

### Task 2 – ML Pipelines
- `Pipeline` + `ColumnTransformer` for reproducible preprocessing
- Stratified cross-validation with `StratifiedKFold`
- Hyperparameter search with `GridSearchCV`
- Production-ready model export with `joblib`
- ROC curves and feature importance analysis

### Task 3 – Multimodal Deep Learning
- CNN feature extraction with frozen ResNet18 backbone
- Feature fusion (image vector + tabular MLP)
- Regression with log-transformed targets
- Huber loss for outlier robustness
- Ablation study comparing modality contributions

---

## Author

**Habib Shah**   
AI/ML Engineering Intern – DevelopersHub Corporation  


