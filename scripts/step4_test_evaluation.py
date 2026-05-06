"""
STEP 4: Test Set Evaluation
=============================
Apply best methods from validation to the test set (2021-2025).
Report final numbers for the paper/presentation.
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

# ── Load ─────────────────────────────────────────────────────
print("Loading features...")
with open(f"{OUT}/data/features.pkl", "rb") as f:
    data = pickle.load(f)

val_features = data["val_features"]
val_labels = data["val_labels"]
test_features = data["test_features"]
test_labels = data["test_labels"]
test_pairs = data["test_pairs"]
FEAT_NAMES = data["feature_names"]
node_feat_2021 = data["node_feat_2021"]

embeddings = np.load(f"{BASE}/node_metadata/node_embeddings.npy").astype(np.float32, copy=False)

print(f"  Test: {test_features.shape}, pos={test_labels.sum()}, neg={(1-test_labels).sum():.0f}")


def evaluate(scores, labels, name=""):
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    si = np.argsort(-scores)
    p100 = labels[si[:100]].mean()
    p500 = labels[si[:500]].mean()
    p1k = labels[si[:1000]].mean()
    p5k = labels[si[:5000]].mean()
    # MRR (mean reciprocal rank for positives)
    ranks = np.where(labels[si] == 1)[0] + 1  # 1-indexed ranks of positives
    mrr = np.mean(1.0 / ranks[:1000])  # MRR over first 1000 positives found
    return {"Method": name, "AUC-ROC": auc, "Avg-Prec": ap,
            "P@100": p100, "P@500": p500, "P@1K": p1k, "P@5K": p5k, "MRR@1K": mrr}


results = []

# ── 1. Semantic similarity ───────────────────────────────────
print("\n1. Semantic similarity...")
scores_sem = test_features[:, FEAT_NAMES.index("semantic_cosine_sim")]
results.append(evaluate(scores_sem, test_labels, "Semantic Similarity"))

# ── 2. Common neighbors ─────────────────────────────────────
print("2. Common neighbors...")
scores_cn = test_features[:, FEAT_NAMES.index("common_neighbors")]
results.append(evaluate(scores_cn, test_labels, "Common Neighbors"))

# ── 3. Adamic-Adar ──────────────────────────────────────────
print("3. Adamic-Adar...")
scores_aa = test_features[:, FEAT_NAMES.index("adamic_adar")]
results.append(evaluate(scores_aa, test_labels, "Adamic-Adar"))

# ── 4. Hand-tuned weighted ───────────────────────────────────
print("4. Hand-tuned weighted...")
scaler = MinMaxScaler()
scaler.fit(val_features)  # fit on val, transform test
test_feat_norm = scaler.transform(test_features)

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
scores_wt = test_feat_norm @ weights
results.append(evaluate(scores_wt, test_labels, "Hand-Tuned Weighted"))

# ── 5. Logistic regression (train on full val, test on test) ─
print("5. Logistic regression...")
scaler2 = StandardScaler()
val_feat_std = scaler2.fit_transform(val_features)
test_feat_std = scaler2.transform(test_features)

lr = LogisticRegression(max_iter=1000, C=1.0)
lr.fit(val_feat_std, val_labels)
scores_lr = lr.predict_proba(test_feat_std)[:, 1]
results.append(evaluate(scores_lr, test_labels, "Logistic Regression"))

# ── 6. Modified embeddings ───────────────────────────────────
print("6. Modified embeddings...")
emb_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
emb_normalized = embeddings / (emb_norms + 1e-10)
nf_scaler = MinMaxScaler()
nf_norm = nf_scaler.fit_transform(node_feat_2021)
mod_emb = np.hstack([emb_normalized, nf_norm * 0.5])
mod_norms = np.linalg.norm(mod_emb, axis=1, keepdims=True)
mod_emb = mod_emb / (mod_norms + 1e-10)
scores_mod = np.array([np.dot(mod_emb[a], mod_emb[b]) for a, b in test_pairs])
results.append(evaluate(scores_mod, test_labels, "Modified Embeddings"))

# ── 7. Combined ─────────────────────────────────────────────
print("7. Combined (Emb+Graph)...")
combined = (
    0.3 * scores_mod +
    0.3 * test_feat_norm[:, FEAT_NAMES.index("common_neighbors")] +
    0.15 * test_feat_norm[:, FEAT_NAMES.index("jaccard")] +
    0.1 * test_feat_norm[:, FEAT_NAMES.index("adamic_adar")] +
    0.05 * test_feat_norm[:, FEAT_NAMES.index("momentum")] +
    0.05 * test_feat_norm[:, FEAT_NAMES.index("nodeA_degree_growth")] +
    0.05 * test_feat_norm[:, FEAT_NAMES.index("nodeB_degree_growth")]
)
results.append(evaluate(combined, test_labels, "Combined (Emb+Graph)"))

# ── Results table ────────────────────────────────────────────
print("\n" + "=" * 110)
print("TEST RESULTS — Predicting New Edges in 2021-2025")
print("=" * 110)
res_df = pd.DataFrame(results)
print(res_df.to_string(index=False, float_format="%.4f"))
res_df.to_csv(f"{OUT}/data/test_results.csv", index=False)

# ── Plot ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

methods_to_plot = {
    "Semantic Similarity": scores_sem,
    "Common Neighbors": scores_cn,
    "Adamic-Adar": scores_aa,
    "Hand-Tuned Weighted": scores_wt,
    "Logistic Regression": scores_lr,
    "Modified Embeddings": scores_mod,
    "Combined (Emb+Graph)": combined,
}

colors = plt.cm.tab10(np.linspace(0, 1, len(methods_to_plot)))
for (name, scores), color in zip(methods_to_plot.items(), colors):
    fpr, tpr, _ = roc_curve(test_labels, scores)
    auc = roc_auc_score(test_labels, scores)
    axes[0].plot(fpr, tpr, label=f"{name} ({auc:.3f})", color=color, linewidth=1.5)

    prec, rec, _ = precision_recall_curve(test_labels, scores)
    ap = average_precision_score(test_labels, scores)
    axes[1].plot(rec, prec, label=f"{name} ({ap:.3f})", color=color, linewidth=1.5)

axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves — Test Set")
axes[0].legend(fontsize=8, loc="lower right")
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curves — Test Set")
axes[1].legend(fontsize=8, loc="upper right")
axes[1].grid(True, alpha=0.3)

plt.suptitle("Test: New Edge Prediction (2021-2025)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/plots/7_test_roc_pr.png", dpi=150)
plt.close()
print("\n  -> Saved 7_test_roc_pr.png")

# ── Comparison bar chart: Val vs Test ────────────────────────
val_df = pd.read_csv(f"{OUT}/data/validation_results.csv")
# Match method names
common_methods = ["Semantic Similarity", "Common Neighbors", "Adamic-Adar",
                  "Hand-Tuned Weighted", "Logistic Regression"]
val_auc = [val_df[val_df["name"] == m]["AUC-ROC"].values[0] for m in common_methods]
test_auc = [res_df[res_df["Method"] == m]["AUC-ROC"].values[0] for m in common_methods]

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(common_methods))
w = 0.35
ax.bar(x - w/2, val_auc, w, label="Validation (2016-2020)", color="#4C72B0", edgecolor="black")
ax.bar(x + w/2, test_auc, w, label="Test (2021-2025)", color="#DD8452", edgecolor="black")
ax.set_xticks(x)
ax.set_xticklabels(common_methods, rotation=15, ha="right")
ax.set_ylabel("AUC-ROC")
ax.set_title("Validation vs Test Performance")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0.6, 1.0)
for i, (v, t) in enumerate(zip(val_auc, test_auc)):
    ax.text(i - w/2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.text(i + w/2, t + 0.005, f"{t:.3f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT}/plots/8_val_vs_test.png", dpi=150)
plt.close()
print("  -> Saved 8_val_vs_test.png")

print("\n✓ Step 4 complete.")
