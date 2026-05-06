"""
STEP 3: Scoring Methods & Validation
======================================
Compare multiple scoring approaches on the validation set (2016-2020):
1. Baseline: Semantic similarity only
2. Baseline: Common neighbors only
3. Weighted feature score (hand-tuned)
4. Learned weights (logistic regression on features — still not a "deep" model)
5. Modified embeddings: concat semantic + graph features
6. Modified embeddings: projection-based blending
"""

import pickle, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from fos_project.paths import FOS_DATA_DIR, RESULTS_DIR, ensure_results_dirs

OUT = str(RESULTS_DIR)
BASE = str(FOS_DATA_DIR)

ensure_results_dirs()

# ── Load precomputed features ────────────────────────────────
print("Loading features...")
with open(f"{OUT}/data/features.pkl", "rb") as f:
    data = pickle.load(f)

val_features = data["val_features"]
val_labels = data["val_labels"]
val_pairs = data["val_pairs"]
test_features = data["test_features"]
test_labels = data["test_labels"]
test_pairs = data["test_pairs"]
FEAT_NAMES = data["feature_names"]

print(f"  Val: {val_features.shape}, Test: {test_features.shape}")
print(f"  Val pos/neg: {val_labels.sum()}/{(1-val_labels).sum():.0f}")


# ── Evaluation helper ────────────────────────────────────────
def evaluate(scores, labels, name=""):
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    si = np.argsort(-scores)
    p50 = labels[si[:50]].mean()
    p100 = labels[si[:100]].mean()
    p500 = labels[si[:500]].mean()
    p1k = labels[si[:1000]].mean()
    p5k = labels[si[:5000]].mean()
    return {"name": name, "AUC-ROC": auc, "Avg-Prec": ap,
            "P@50": p50, "P@100": p100, "P@500": p500,
            "P@1K": p1k, "P@5K": p5k}


results = []

# ── Method 1: Semantic similarity only ───────────────────────
print("\nMethod 1: Semantic similarity baseline...")
scores_sem = val_features[:, FEAT_NAMES.index("semantic_cosine_sim")]
results.append(evaluate(scores_sem, val_labels, "Semantic Similarity"))

# ── Method 2: Common neighbors only ─────────────────────────
print("Method 2: Common neighbors baseline...")
scores_cn = val_features[:, FEAT_NAMES.index("common_neighbors")]
results.append(evaluate(scores_cn, val_labels, "Common Neighbors"))

# ── Method 3: Jaccard coefficient ────────────────────────────
print("Method 3: Jaccard coefficient...")
scores_jc = val_features[:, FEAT_NAMES.index("jaccard")]
results.append(evaluate(scores_jc, val_labels, "Jaccard Coefficient"))

# ── Method 4: Adamic-Adar ───────────────────────────────────
print("Method 4: Adamic-Adar index...")
scores_aa = val_features[:, FEAT_NAMES.index("adamic_adar")]
results.append(evaluate(scores_aa, val_labels, "Adamic-Adar"))

# ── Method 5: Preferential attachment ────────────────────────
print("Method 5: Preferential attachment...")
scores_pa = val_features[:, FEAT_NAMES.index("pref_attachment")]
results.append(evaluate(scores_pa, val_labels, "Pref. Attachment"))

# ── Method 6: Hand-tuned weighted score ──────────────────────
print("Method 6: Hand-tuned weighted score...")
scaler = MinMaxScaler()
feat_norm = scaler.fit_transform(val_features)

weights = np.zeros(len(FEAT_NAMES))
weights[FEAT_NAMES.index("semantic_cosine_sim")] = 0.15
weights[FEAT_NAMES.index("common_neighbors")] = 0.15
weights[FEAT_NAMES.index("jaccard")] = 0.15
weights[FEAT_NAMES.index("adamic_adar")] = 0.10
weights[FEAT_NAMES.index("pref_attachment")] = 0.05
weights[FEAT_NAMES.index("momentum")] = 0.10
weights[FEAT_NAMES.index("sum_last3")] = 0.05
weights[FEAT_NAMES.index("nodeA_degree_growth")] = 0.05
weights[FEAT_NAMES.index("nodeA_paper_growth")] = 0.05
weights[FEAT_NAMES.index("nodeB_degree_growth")] = 0.05
weights[FEAT_NAMES.index("nodeB_paper_growth")] = 0.05
weights[FEAT_NAMES.index("resource_alloc")] = 0.05
scores_weighted = feat_norm @ weights
results.append(evaluate(scores_weighted, val_labels, "Hand-Tuned Weighted"))

# ── Method 7: Logistic regression on features ────────────────
print("Method 7: Logistic regression (learned weights)...")
scaler2 = StandardScaler()
feat_std = scaler2.fit_transform(val_features)

# Use 70% for fitting, 30% for reporting (within validation set)
np.random.seed(42)
indices = np.random.permutation(len(val_labels))
split = int(0.7 * len(indices))
train_idx = indices[:split]
eval_idx = indices[split:]

lr = LogisticRegression(max_iter=1000, C=1.0)
lr.fit(feat_std[train_idx], val_labels[train_idx])
scores_lr_eval = lr.predict_proba(feat_std[eval_idx])[:, 1]
results.append(evaluate(scores_lr_eval, val_labels[eval_idx], "Logistic Regression"))

# Also get full val scores for comparison
scores_lr_full = lr.predict_proba(feat_std)[:, 1]

# Print learned feature importances
print("\n  Logistic Regression feature importances:")
coef = lr.coef_[0]
sorted_idx = np.argsort(-np.abs(coef))
for i in sorted_idx:
    print(f"    {FEAT_NAMES[i]:<25} {coef[i]:>8.4f}")

# ── Method 8: Modified embeddings with projection ───────────
print("\nMethod 8: Modified embeddings (projection-blended)...")
# Load raw embeddings
embeddings = np.load(f"{BASE}/node_metadata/node_embeddings.npy").astype(np.float32, copy=False)
node_feat_2016 = data["node_feat_2016"]

# Normalize node features
nf_scaler = MinMaxScaler()
nf_norm = nf_scaler.fit_transform(node_feat_2016)

# Strategy: scale up graph features to match embedding magnitude
# Embeddings have norm ~75, so scale graph features to contribute meaningfully
emb_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
emb_normalized = embeddings / (emb_norms + 1e-10)

# Try different blending weights
best_alpha = 0
best_auc = 0
for alpha in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
    mod_emb = np.hstack([emb_normalized, nf_norm * alpha])
    mod_norms = np.linalg.norm(mod_emb, axis=1, keepdims=True)
    mod_emb = mod_emb / (mod_norms + 1e-10)

    # Score eval pairs
    scores_mod = np.array([np.dot(mod_emb[a], mod_emb[b]) for a, b in val_pairs])
    auc = roc_auc_score(val_labels, scores_mod)
    print(f"    alpha={alpha:<5.1f}  AUC-ROC={auc:.4f}")
    if auc > best_auc:
        best_auc = auc
        best_alpha = alpha

print(f"  Best alpha: {best_alpha}")
mod_emb = np.hstack([emb_normalized, nf_norm * best_alpha])
mod_norms = np.linalg.norm(mod_emb, axis=1, keepdims=True)
mod_emb = mod_emb / (mod_norms + 1e-10)
scores_modemb = np.array([np.dot(mod_emb[a], mod_emb[b]) for a, b in val_pairs])
results.append(evaluate(scores_modemb, val_labels, f"Modified Emb (α={best_alpha})"))

# ── Method 9: Combined — modified embedding + graph features ─
print("\nMethod 9: Combined score (embedding sim + graph features)...")
# Combine modified embedding similarity with key graph features
feat_norm_full = scaler.transform(val_features)
combined_score = (
    0.3 * scores_modemb +
    0.3 * feat_norm_full[:, FEAT_NAMES.index("common_neighbors")] +
    0.15 * feat_norm_full[:, FEAT_NAMES.index("jaccard")] +
    0.1 * feat_norm_full[:, FEAT_NAMES.index("adamic_adar")] +
    0.05 * feat_norm_full[:, FEAT_NAMES.index("momentum")] +
    0.05 * feat_norm_full[:, FEAT_NAMES.index("nodeA_degree_growth")] +
    0.05 * feat_norm_full[:, FEAT_NAMES.index("nodeB_degree_growth")]
)
results.append(evaluate(combined_score, val_labels, "Combined (Emb+Graph)"))

# ── Print results table ─────────────────────────────────────
print("\n" + "=" * 100)
print("VALIDATION RESULTS (predicting new edges in 2016-2020)")
print("=" * 100)
res_df = pd.DataFrame(results)
print(res_df.to_string(index=False, float_format="%.4f"))
res_df.to_csv(f"{OUT}/data/validation_results.csv", index=False)

# ── Plot ROC curves ──────────────────────────────────────────
print("\nPlotting ROC and PR curves...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Key methods to plot
methods_to_plot = {
    "Semantic Similarity": scores_sem,
    "Common Neighbors": scores_cn,
    "Adamic-Adar": scores_aa,
    "Hand-Tuned Weighted": scores_weighted,
    "Logistic Regression": scores_lr_full,
    f"Modified Emb (α={best_alpha})": scores_modemb,
    "Combined (Emb+Graph)": combined_score,
}

colors = plt.cm.tab10(np.linspace(0, 1, len(methods_to_plot)))

for (name, scores), color in zip(methods_to_plot.items(), colors):
    lbl = val_labels
    if name == "Logistic Regression":
        # Use full val scores
        lbl = val_labels
        scores = scores_lr_full

    fpr, tpr, _ = roc_curve(lbl, scores)
    auc = roc_auc_score(lbl, scores)
    axes[0].plot(fpr, tpr, label=f"{name} ({auc:.3f})", color=color, linewidth=1.5)

    prec, rec, _ = precision_recall_curve(lbl, scores)
    ap = average_precision_score(lbl, scores)
    axes[1].plot(rec, prec, label=f"{name} ({ap:.3f})", color=color, linewidth=1.5)

axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves")
axes[0].legend(fontsize=8, loc="lower right")
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curves")
axes[1].legend(fontsize=8, loc="upper right")
axes[1].grid(True, alpha=0.3)

plt.suptitle("Validation: New Edge Prediction (2016-2020)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/plots/5_roc_pr_curves.png", dpi=150)
plt.close()
print("  -> Saved 5_roc_pr_curves.png")

# ── Feature importance bar chart ─────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
sorted_idx = np.argsort(-np.abs(coef))
ax.barh([FEAT_NAMES[i] for i in sorted_idx], np.abs(coef[sorted_idx]),
        color=["#55A868" if coef[i] > 0 else "#C44E52" for i in sorted_idx],
        edgecolor="black")
ax.set_xlabel("|Coefficient|")
ax.set_title("Logistic Regression Feature Importance (green=positive, red=negative)")
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(f"{OUT}/plots/6_feature_importance.png", dpi=150)
plt.close()
print("  -> Saved 6_feature_importance.png")

print("\n✓ Step 3 complete.")
