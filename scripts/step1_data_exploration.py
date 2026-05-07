"""
STEP 1: Data Exploration & Statistics
======================================
Understand the FoS dataset: node distribution, pair growth over time,
degree distributions, embedding properties.
"""

import os, json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from fos_project.paths import FOS_DATA_DIR, RESULTS_DIR, ensure_results_dirs

BASE = str(FOS_DATA_DIR)
OUT = str(RESULTS_DIR)
YEARS = list(range(2002, 2026))

ensure_results_dirs()

# ── Load everything ──────────────────────────────────────────
print("Loading data...")
embeddings = np.load(f"{BASE}/node_metadata/node_embeddings.npy").astype(np.float32, copy=False)
with open(f"{BASE}/node_metadata/node_id_to_index.json") as f:
    id2idx = json.load(f)
nodes_df = pd.read_csv(f"{BASE}/node_metadata/nodes.csv")
num_nodes = len(id2idx)

pair_data = {}
for y in YEARS:
    csv_path = f"{BASE}/pair_counts_openalex/{y}/{y}.csv"
    if os.path.exists(csv_path):
        pair_data[y] = pd.read_csv(csv_path)

# Convert pairs to index-based
pair_counts = defaultdict(lambda: defaultdict(int))
pairs_by_year = {}
for y in YEARS:
    year_pairs = set()
    if y in pair_data:
        df = pair_data[y]
        for src, dst, count in zip(df["src"], df["dst"], df["paper_count"]):
            si, di = id2idx.get(src), id2idx.get(dst)
            if si is not None and di is not None:
                p = (min(si, di), max(si, di))
                pair_counts[p][y] = count
                year_pairs.add(p)
    pairs_by_year[y] = year_pairs

print(f"  {num_nodes} nodes, {len(pair_counts):,} unique pairs\n")

# ── 1.1 Node hierarchy distribution ─────────────────────────
print("1.1 Node hierarchy distribution")
level_counts = nodes_df["level"].value_counts().sort_index()
print(level_counts.to_string())

fig, ax = plt.subplots(figsize=(8, 5))
level_counts.plot(kind="bar", ax=ax, color="#4C72B0", edgecolor="black")
ax.set_xlabel("Hierarchy Level")
ax.set_ylabel("Number of Nodes")
ax.set_title("Node Distribution by Hierarchy Level")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(level_counts):
    ax.text(i, v + 20, str(v), ha="center", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUT}/plots/1_node_hierarchy.png", dpi=150)
plt.close()
print("  -> Saved 1_node_hierarchy.png\n")

# ── 1.2 Pair count growth over years ────────────────────────
print("1.2 Pair count growth over years")
yearly_stats = []
cumulative_pairs = set()
for y in YEARS:
    yp = pairs_by_year[y]
    new_this_year = yp - cumulative_pairs
    cumulative_pairs |= yp
    total_papers = sum(pair_counts[p][y] for p in yp)
    yearly_stats.append({
        "year": y,
        "active_pairs": len(yp),
        "new_pairs": len(new_this_year),
        "cumulative_pairs": len(cumulative_pairs),
        "total_papers": total_papers,
        "avg_papers_per_pair": total_papers / max(len(yp), 1),
    })

stats_df = pd.DataFrame(yearly_stats)
print(stats_df.to_string(index=False))
stats_df.to_csv(f"{OUT}/data/yearly_stats.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].plot(stats_df["year"], stats_df["active_pairs"], "o-", color="#4C72B0")
axes[0, 0].set_title("Active Pairs per Year")
axes[0, 0].set_ylabel("Count")
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].bar(stats_df["year"], stats_df["new_pairs"], color="#DD8452", edgecolor="black")
axes[0, 1].set_title("New Pairs Appearing Each Year")
axes[0, 1].set_ylabel("Count")
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(stats_df["year"], stats_df["cumulative_pairs"], "o-", color="#55A868")
axes[1, 0].set_title("Cumulative Unique Pairs Over Time")
axes[1, 0].set_ylabel("Count")
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].plot(stats_df["year"], stats_df["total_papers"], "o-", color="#C44E52")
axes[1, 1].set_title("Total Papers per Year")
axes[1, 1].set_ylabel("Count")
axes[1, 1].grid(True, alpha=0.3)

for ax in axes.flat:
    ax.set_xlabel("Year")
plt.suptitle("FoS Dataset: Temporal Growth Statistics", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/plots/2_temporal_growth.png", dpi=150)
plt.close()
print("  -> Saved 2_temporal_growth.png\n")

# ── 1.3 Node degree distribution (at 2015 cutoff) ──────────
print("1.3 Node degree distribution at training cutoff (2015)")
node_degree_2015 = defaultdict(int)
train_pairs = set()
for y in range(2002, 2016):
    for p in pairs_by_year[y]:
        train_pairs.add(p)
for (a, b) in train_pairs:
    node_degree_2015[a] += 1
    node_degree_2015[b] += 1

degrees = [node_degree_2015.get(i, 0) for i in range(num_nodes)]
degrees = np.array(degrees)
print(f"  Mean degree: {degrees.mean():.1f}")
print(f"  Median degree: {np.median(degrees):.1f}")
print(f"  Max degree: {degrees.max()}")
print(f"  Nodes with 0 edges: {(degrees == 0).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(degrees, bins=50, color="#4C72B0", edgecolor="black", alpha=0.8)
axes[0].set_title("Node Degree Distribution (2002-2015)")
axes[0].set_xlabel("Degree")
axes[0].set_ylabel("Count")
axes[0].grid(True, alpha=0.3)

axes[1].hist(degrees[degrees > 0], bins=50, color="#55A868", edgecolor="black", alpha=0.8, log=True)
axes[1].set_title("Node Degree Distribution (log scale, degree > 0)")
axes[1].set_xlabel("Degree")
axes[1].set_ylabel("Count (log)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT}/plots/3_degree_distribution.png", dpi=150)
plt.close()
print("  -> Saved 3_degree_distribution.png\n")

# ── 1.4 Embedding properties ────────────────────────────────
print("1.4 Embedding properties")
norms = np.linalg.norm(embeddings, axis=1)
print(f"  Embedding shape: {embeddings.shape}")
print(f"  L2 norm — mean: {norms.mean():.4f}, std: {norms.std():.4f}, min: {norms.min():.4f}, max: {norms.max():.4f}")

# Sample pairwise cosine similarities
np.random.seed(42)
sample_idx = np.random.choice(num_nodes, size=min(500, num_nodes), replace=False)
sample_emb = embeddings[sample_idx]
# Normalize
sample_norm = sample_emb / (np.linalg.norm(sample_emb, axis=1, keepdims=True) + 1e-10)
sim_matrix = np.einsum("ij,kj->ik", sample_norm, sample_norm, optimize=True)
# Get upper triangle (excluding diagonal)
upper_tri = sim_matrix[np.triu_indices(len(sample_idx), k=1)]
print(f"  Pairwise cosine similarity (sample of {len(sample_idx)} nodes):")
print(f"    mean: {upper_tri.mean():.4f}, std: {upper_tri.std():.4f}")
print(f"    min: {upper_tri.min():.4f}, max: {upper_tri.max():.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(upper_tri, bins=80, color="#4C72B0", edgecolor="black", alpha=0.8)
ax.set_title("Pairwise Cosine Similarity Distribution (sample)")
ax.set_xlabel("Cosine Similarity")
ax.set_ylabel("Count")
ax.axvline(upper_tri.mean(), color="red", linestyle="--", label=f"Mean={upper_tri.mean():.3f}")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/plots/4_embedding_similarity.png", dpi=150)
plt.close()
print("  -> Saved 4_embedding_similarity.png\n")

# ── 1.5 Top connected pairs ─────────────────────────────────
print("1.5 Top 15 most connected pairs (by total papers 2002-2015)")
pair_totals = []
for p, yearly in pair_counts.items():
    total = sum(yearly.get(y, 0) for y in range(2002, 2016))
    if total > 0:
        pair_totals.append((p, total))
pair_totals.sort(key=lambda x: -x[1])

idx2name = {}
for _, row in nodes_df.iterrows():
    idx2name[row["node_index"]] = row["display_name"]

print(f"  {'Node A':<30} {'Node B':<30} {'Total Papers':>12}")
print("  " + "-" * 74)
for (a, b), total in pair_totals[:15]:
    na = idx2name.get(a, f"Node_{a}")
    nb = idx2name.get(b, f"Node_{b}")
    print(f"  {na:<30} {nb:<30} {total:>12,}")

# ── 1.6 Train/Val/Test split summary ────────────────────────
print("\n1.6 Train / Validation / Test split")
train_e = set()
for y in range(2002, 2016):
    train_e |= pairs_by_year.get(y, set())
val_e = set()
for y in range(2016, 2021):
    val_e |= pairs_by_year.get(y, set())
test_e = set()
for y in range(2021, 2026):
    test_e |= pairs_by_year.get(y, set())

val_new = val_e - train_e
test_new = test_e - (train_e | val_e)

print(f"  Train (2002-2015):  {len(train_e):>8,} edges")
print(f"  Val   (2016-2020):  {len(val_e):>8,} edges total, {len(val_new):>6,} new")
print(f"  Test  (2021-2025):  {len(test_e):>8,} edges total, {len(test_new):>6,} new")
print(f"  Max possible pairs: {num_nodes * (num_nodes - 1) // 2:>8,}")
print(f"  Density (train):    {len(train_e) / (num_nodes * (num_nodes - 1) // 2) * 100:.2f}%")

print("\n✓ Step 1 complete. All plots saved to results/plots/")
