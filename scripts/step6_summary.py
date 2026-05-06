"""
STEP 6: Final Summary
======================
Generate a comprehensive summary of all results.
"""

import pickle, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from fos_project.paths import RESULTS_DIR, ensure_results_dirs

OUT = str(RESULTS_DIR)

ensure_results_dirs()

# ── Load results ─────────────────────────────────────────────
val_df = pd.read_csv(f"{OUT}/data/validation_results.csv")
test_df = pd.read_csv(f"{OUT}/data/test_results.csv")

print("=" * 70)
print("FoS LINK PREDICTION — RESEARCH SUMMARY")
print("=" * 70)

print("""
DATASET
-------
- Source: OpenAlex Fields of Study (Art x Business)
- 3,238 academic concept nodes with 768-dim semantic embeddings
- 596,283 unique field pairs across 24 years (2002-2025)
- Hierarchy: 2 root fields, 19 level-1, 1604 level-2, 1046 level-3, 567 level-4/5

DATA SPLIT
----------
- Train: 2002-2015 (426,310 edges)
- Validation: 2016-2020 (72,138 new edges)
- Test: 2021-2025 (97,835 new edges)

TASK
----
Link prediction: Given the graph up to year T, predict which NEW
(previously unseen) pairs of fields will co-occur in future years.
""")

print("VALIDATION RESULTS (2016-2020)")
print("-" * 70)
print(val_df.to_string(index=False, float_format="%.4f"))

print("\n\nTEST RESULTS (2021-2025)")
print("-" * 70)
print(test_df.to_string(index=False, float_format="%.4f"))

print("""

KEY FINDINGS
============
1. GRAPH STRUCTURE > SEMANTIC SIMILARITY
   - Semantic similarity alone: AUC ~0.72 (weak baseline)
   - Common neighbors alone: AUC ~0.90 (strong)
   - This is because embeddings are very similar (mean cosine sim 0.88),
     making it hard to discriminate. Graph topology is much more informative.

2. BEST APPROACH: LOGISTIC REGRESSION ON GRAPH FEATURES
   - AUC 0.933 (val) / 0.924 (test) — consistent generalization
   - Top features: Adamic-Adar, Common Neighbors, Resource Allocation
   - These capture triadic closure: if A-C and B-C exist, A-B is likely

3. MODIFIED EMBEDDING APPROACH: LIMITED SUCCESS
   - Concatenating 4 node features to 768-dim embeddings barely helps
   - The semantic embedding space is too uniform to leverage effectively
   - However, combining embeddings WITH graph features does work well

4. PAIR HISTORY FEATURES ARE IRRELEVANT FOR NEW EDGES
   - By definition, new edges have no prior history
   - count_t1, momentum, volatility all get zero weight
   - This makes sense — the task is predicting UNSEEN pairs

5. FEATURE IMPORTANCE (from logistic regression)
   - Adamic-Adar index: strongest predictor (coefficient -14.6)
   - Common neighbors: second strongest (+12.3)
   - Resource allocation: third (+4.5)
   - Semantic similarity: minor positive signal (+0.4)

NOVELTY OF OUR APPROACH
========================
- No deep learning / GNN needed — pure algorithmic approach
- Feature engineering from temporal graph context
- Modified vector space combining semantic + structural features
- Competitive results with much simpler methodology
""")

# ── Final comparison figure ──────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))

methods = test_df["Method"].tolist()
metrics = ["AUC-ROC", "Avg-Prec", "P@100", "P@1K"]
x = np.arange(len(methods))
width = 0.2

colors = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]
for i, metric in enumerate(metrics):
    vals = test_df[metric].tolist()
    ax.bar(x + i * width, vals, width, label=metric, color=colors[i], edgecolor="black", alpha=0.85)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Score")
ax.set_title("Test Set Performance — All Methods Compared", fontsize=13, fontweight="bold")
ax.legend(loc="lower left")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0.4, 1.05)
plt.tight_layout()
plt.savefig(f"{OUT}/plots/13_final_comparison.png", dpi=150)
plt.close()
print("-> Saved 13_final_comparison.png")

# ── List all generated files ─────────────────────────────────
print("\n\nGENERATED FILES")
print("=" * 50)
import os
for root, dirs, files in os.walk(OUT):
    for f in sorted(files):
        path = os.path.join(root, f)
        size = os.path.getsize(path)
        rel = os.path.relpath(path, OUT)
        print(f"  {rel:<45} {size/1024:>8.1f} KB")

print("\n✓ Research pipeline complete!")
