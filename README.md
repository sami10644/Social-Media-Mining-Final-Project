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
├── results/
│   ├── plots/                    # All 13 figures
│   ├── data/                     # CSV results
│   └── FoS_Link_Prediction_Report.pdf  # Full report
├── step1_data_exploration.py     # Dataset stats and visualizations
├── step2_feature_engineering.py  # Compute 22 features for all pairs
├── step3_scoring_validation.py   # Compare 9 methods on validation set
├── step4_test_evaluation.py      # Final test set evaluation
├── step5_visualization.py        # t-SNE, temporal evolution, distributions
├── step6_summary.py              # Summary of findings
├── generate_report.py            # Generate the PDF report
├── project_paths.py              # Shared repo-relative path configuration
├── requirements.txt              # Python dependencies
├── tests/                        # Lightweight regression tests
└── fos_pipeline.py               # Initial prototype pipeline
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
```

If you keep data or outputs outside the repo, override the defaults:

```bash
export FOS_DATA_DIR=/path/to/Art_Business
export FOS_RESULTS_DIR=/path/to/results
```

## Reproduce the Pipeline

```bash
python step1_data_exploration.py
python step2_feature_engineering.py
python step3_scoring_validation.py
python step4_test_evaluation.py
python step5_visualization.py
python step6_summary.py
python generate_report.py
```

`step2_feature_engineering.py` regenerates `results/data/features.pkl`, which is intentionally ignored because it is a derived intermediate file.

## Validate the Project

```bash
python -m compileall *.py tests
pytest
```

## Key Findings

1. **Graph structure beats semantic similarity** by a wide margin (0.90+ vs 0.72 AUC)
2. **Adamic-Adar and common neighbors** are the strongest predictors (triadic closure)
3. **Modified embedding concatenation** has limited effectiveness due to dimensional imbalance (4 features vs 768 embedding dims)
4. **No deep learning needed** for competitive link prediction on this dataset
