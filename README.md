# Predicting Emerging Interdisciplinary Fields of Study

A vector space and graph feature approach to link prediction on the OpenAlex FoS dataset.

## Team
- Abdullah As Sami
- Vishnu Pujari
- Mohaimin Rafi
- Tahsun Rahman Khan

## Overview

This project predicts which pairs of academic fields will co-occur for the first time in future years. Using the OpenAlex Fields of Study dataset (3,238 concepts under Art and Business, 24 years of co-occurrence data), we engineer 22 graph-based features and evaluate multiple scoring methods for link prediction.

**Key Result:** 0.924 AUC-ROC on the test set (2021-2025) using logistic regression on graph-structural features, without any deep learning.

## Repository Structure

```
├── fos/                          # FoS dataset (Art_Business)
│   └── Art_Business/
│       ├── node_metadata/        # Node embeddings, metadata
│       └── pair_counts_openalex/ # Yearly pair counts (2002-2025)
├── scripts/                      # Runnable pipeline and report scripts
│   ├── step1_data_exploration.py
│   ├── step2_feature_engineering.py
│   ├── step3_scoring_validation.py
│   ├── step4_test_evaluation.py
│   ├── step5_visualization.py
│   ├── step6_summary.py
│   ├── generate_report.py
│   └── fos_pipeline.py           # Initial prototype pipeline
├── src/
│   └── fos_project/
│       └── paths.py              # Shared repo-relative path configuration
├── tests/                        # Lightweight regression tests
├── results/
│   ├── plots/                    # All 13 figures
│   ├── data/                     # CSV results
│   └── FoS_Link_Prediction_Report.pdf  # Full report
├── requirements.txt              # Python dependencies
└── pyproject.toml                # Editable local package metadata
```

## Methods Compared

| Method | AUC-ROC (Test) |
|---|---|
| Semantic Similarity (baseline) | 0.717 |
| Common Neighbors | 0.900 |
| Adamic-Adar | 0.905 |
| Hand-Tuned Weighted | 0.900 |
| **Logistic Regression** | **0.924** |
| Modified Embeddings | 0.716 |
| Combined (Emb+Graph) | 0.904 |

## Setup

The scripts default to the checked-in dataset at `fos/Art_Business` and write generated artifacts to `results/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

If you keep data or outputs outside the repo, override the defaults:

```bash
export FOS_DATA_DIR=/path/to/Art_Business
export FOS_RESULTS_DIR=/path/to/results
```

## Reproduce the Pipeline

```bash
python scripts/step1_data_exploration.py
python scripts/step2_feature_engineering.py
python scripts/step3_scoring_validation.py
python scripts/step4_test_evaluation.py
python scripts/step5_visualization.py
python scripts/step6_summary.py
python scripts/generate_report.py
```

`scripts/step2_feature_engineering.py` regenerates `results/data/features.pkl`, which is intentionally ignored because it is a derived intermediate file.

## Validate the Project

```bash
python -m compileall scripts src tests
pytest
```

## Key Findings

1. **Graph structure beats semantic similarity** by a wide margin (0.90+ vs 0.72 AUC)
2. **Adamic-Adar and common neighbors** are the strongest predictors (triadic closure)
3. **Modified embedding concatenation** has limited effectiveness due to dimensional imbalance (4 features vs 768 embedding dims)
4. **No deep learning needed** for competitive link prediction on this dataset
