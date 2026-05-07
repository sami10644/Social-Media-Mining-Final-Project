"""
STEP 5: Visualization & Analysis
==================================
- t-SNE of node embeddings colored by hierarchy level
- Cluster analysis of modified embeddings
- Top predicted new edges (case studies)
- Temporal evolution of key pairs
"""

import os, json, pickle, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from collections import defaultdict
from fos_project.paths import FOS_DATA_DIR, RESULTS_DIR, ensure_results_dirs

BASE = str(FOS_DATA_DIR)
OUT = str(RESULTS_DIR)
YEARS = list(range(2002, 2026))

ensure_results_dirs()

# ── Load everything ──────────────────────────────────────────
print("Loading data...")
embeddings = np.load(f"{BASE}/node_metadata/node_embeddings.npy").astype(np.float32, copy=False)
nodes_df = pd.read_csv(f"{BASE}/node_metadata/nodes.csv")
with open(f"{BASE}/node_metadata/node_id_to_index.json") as f:
    id2idx = json.load(f)

with open(f"{OUT}/data/features.pkl", "rb") as f:
    data = pickle.load(f)

num_nodes = len(id2idx)
idx2name = dict(zip(nodes_df["node_index"], nodes_df["display_name"]))
idx2level = dict(zip(nodes_df["node_index"], nodes_df["level"]))

# Load pair counts
pair_counts = defaultdict(lambda: defaultdict(int))
pairs_by_year = {}
for y in YEARS:
    csv_path = f"{BASE}/pair_counts_openalex/{y}/{y}.csv"
    year_pairs = set()
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        for src, dst, count in zip(df["src"], df["dst"], df["paper_count"]):
            si, di = id2idx.get(src), id2idx.get(dst)
            if si is not None and di is not None:
                p = (min(si, di), max(si, di))
                pair_counts[p][y] = count
                year_pairs.add(p)
    pairs_by_year[y] = year_pairs

# ── 5.1 t-SNE of original embeddings ────────────────────────
print("\n5.1 t-SNE of semantic embeddings...")
# Use a random subset for speed
np.random.seed(42)
sample_n = min(1500, num_nodes)
sample_idx = np.random.choice(num_nodes, size=sample_n, replace=False)
sample_emb = embeddings[sample_idx]

# Normalize
sample_norm = sample_emb / (np.linalg.norm(sample_emb, axis=1, keepdims=True) + 1e-10)

tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
coords = tsne.fit_transform(sample_norm)

levels = [idx2level.get(i, 0) for i in sample_idx]

fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(coords[:, 0], coords[:, 1], c=levels, cmap="viridis",
                     alpha=0.6, s=15, edgecolors="none")
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label("Hierarchy Level")
ax.set_title("t-SNE of Semantic Embeddings (colored by hierarchy level)")
ax.set_xlabel("t-SNE 1")
ax.set_ylabel("t-SNE 2")
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(f"{OUT}/plots/9_tsne_semantic.png", dpi=150)
plt.close()
print("  -> Saved 9_tsne_semantic.png")

# ── 5.2 t-SNE of modified embeddings ────────────────────────
print("\n5.2 t-SNE of modified embeddings...")
node_feat_2021 = data["node_feat_2021"]
nf_scaler = MinMaxScaler()
nf_norm = nf_scaler.fit_transform(node_feat_2021)

emb_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)
mod_emb = np.hstack([emb_norm, nf_norm * 5.0])
mod_emb = mod_emb / (np.linalg.norm(mod_emb, axis=1, keepdims=True) + 1e-10)

sample_mod = mod_emb[sample_idx]
tsne2 = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
coords2 = tsne2.fit_transform(sample_mod)

# Color by degree (popularity) up to 2021
node_degree_2021 = defaultdict(int)
for y in range(2002, 2021):
    for p in pairs_by_year.get(y, set()):
        node_degree_2021[p[0]] += 1
        node_degree_2021[p[1]] += 1
deg_vals = [node_degree_2021.get(i, 0) for i in sample_idx]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

axes[0].scatter(coords2[:, 0], coords2[:, 1], c=levels, cmap="viridis",
                alpha=0.6, s=15, edgecolors="none")
axes[0].set_title("Modified Embeddings — Colored by Hierarchy Level")
axes[0].set_xlabel("t-SNE 1")
axes[0].set_ylabel("t-SNE 2")
axes[0].grid(True, alpha=0.2)

sc = axes[1].scatter(coords2[:, 0], coords2[:, 1], c=np.log1p(deg_vals), cmap="hot_r",
                     alpha=0.6, s=15, edgecolors="none")
plt.colorbar(sc, ax=axes[1], label="log(degree)")
axes[1].set_title("Modified Embeddings — Colored by Node Popularity")
axes[1].set_xlabel("t-SNE 1")
axes[1].set_ylabel("t-SNE 2")
axes[1].grid(True, alpha=0.2)

plt.suptitle("t-SNE of Modified Embeddings (semantic + graph features)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/plots/10_tsne_modified.png", dpi=150)
plt.close()
print("  -> Saved 10_tsne_modified.png")

# ── 5.3 Top predicted new edges (case studies) ──────────────
print("\n5.3 Top predicted new edges...")
test_features = data["test_features"]
test_labels = data["test_labels"]
test_pairs = data["test_pairs"]
FEAT_NAMES = data["feature_names"]

# Train LR on val, predict on test
val_features = data["val_features"]
val_labels = data["val_labels"]
scaler2 = StandardScaler()
val_std = scaler2.fit_transform(val_features)
test_std = scaler2.transform(test_features)
lr = LogisticRegression(max_iter=1000, C=1.0)
lr.fit(val_std, val_labels)
scores = lr.predict_proba(test_std)[:, 1]

sorted_idx = np.argsort(-scores)

print("\n  Top 20 correctly predicted NEW edges (true positives):")
print(f"  {'Rank':<6} {'Score':>7} {'Node A':<30} {'Node B':<30}")
print("  " + "-" * 75)
count = 0
for rank, i in enumerate(sorted_idx):
    if test_labels[i] == 1 and count < 20:
        a, b = test_pairs[i]
        na = idx2name.get(a, f"Node_{a}")
        nb = idx2name.get(b, f"Node_{b}")
        print(f"  {rank+1:<6} {scores[i]:>7.4f} {na:<30} {nb:<30}")
        count += 1

print("\n  Top 10 FALSE POSITIVES (predicted but didn't appear):")
print(f"  {'Rank':<6} {'Score':>7} {'Node A':<30} {'Node B':<30}")
print("  " + "-" * 75)
count = 0
for rank, i in enumerate(sorted_idx):
    if test_labels[i] == 0 and count < 10:
        a, b = test_pairs[i]
        na = idx2name.get(a, f"Node_{a}")
        nb = idx2name.get(b, f"Node_{b}")
        print(f"  {rank+1:<6} {scores[i]:>7.4f} {na:<30} {nb:<30}")
        count += 1

# ── 5.4 Temporal evolution of interesting pairs ─────────────
print("\n5.4 Temporal evolution of interesting pairs...")

# Find pairs that appeared as new edges in test period with high counts
test_new = data["test_new_edges"]
pair_total_test = []
for p in test_new:
    total = sum(pair_counts[p].get(y, 0) for y in range(2021, 2026))
    pair_total_test.append((p, total))
pair_total_test.sort(key=lambda x: -x[1])

# Plot temporal evolution for top 8 new edges
top_pairs = pair_total_test[:8]

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for idx, ((a, b), _) in enumerate(top_pairs):
    counts_over_time = [pair_counts[(a, b)].get(y, 0) for y in YEARS]
    na = idx2name.get(a, f"{a}")[:20]
    nb = idx2name.get(b, f"{b}")[:20]

    axes[idx].bar(YEARS, counts_over_time, color="#4C72B0", edgecolor="black", alpha=0.8)
    axes[idx].axvline(x=2015.5, color="red", linestyle="--", alpha=0.5, label="Train cutoff")
    axes[idx].axvline(x=2020.5, color="orange", linestyle="--", alpha=0.5, label="Val cutoff")
    axes[idx].set_title(f"{na}\n+ {nb}", fontsize=9)
    axes[idx].set_xlabel("Year", fontsize=8)
    axes[idx].set_ylabel("Papers", fontsize=8)
    axes[idx].tick_params(axis="x", rotation=45, labelsize=7)
    if idx == 0:
        axes[idx].legend(fontsize=7)

plt.suptitle("Temporal Evolution of Top New Edges (appeared in test period 2021-2025)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/plots/11_temporal_evolution.png", dpi=150)
plt.close()
print("  -> Saved 11_temporal_evolution.png")

# ── 5.5 Feature distribution: positive vs negative ─────────
print("\n5.5 Feature distributions...")
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

key_features = ["common_neighbors", "jaccard", "adamic_adar", "resource_alloc",
                "pref_attachment", "semantic_cosine_sim", "nodeA_recent_degree", "nodeB_recent_degree"]

for idx, feat_name in enumerate(key_features):
    fi = FEAT_NAMES.index(feat_name)
    pos_vals = test_features[test_labels == 1, fi]
    neg_vals = test_features[test_labels == 0, fi]

    # Clip outliers for visualization
    p99 = np.percentile(np.concatenate([pos_vals, neg_vals]), 99)
    pos_clipped = np.clip(pos_vals, 0, p99)
    neg_clipped = np.clip(neg_vals, 0, p99)

    axes[idx].hist(neg_clipped, bins=50, alpha=0.5, label="Negative", color="#C44E52", density=True)
    axes[idx].hist(pos_clipped, bins=50, alpha=0.5, label="Positive", color="#55A868", density=True)
    axes[idx].set_title(feat_name, fontsize=10)
    axes[idx].legend(fontsize=7)
    axes[idx].grid(True, alpha=0.2)

plt.suptitle("Feature Distributions: Positive (new edges) vs Negative (non-edges)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/plots/12_feature_distributions.png", dpi=150)
plt.close()
print("  -> Saved 12_feature_distributions.png")

print("\n✓ Step 5 complete. All visualizations saved.")
