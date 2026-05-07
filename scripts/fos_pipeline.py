"""
FoS Link Prediction Pipeline — Predicting new field co-occurrences
using modified vector embeddings (no ML training).
"""

import os, json, numpy as np, pandas as pd
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score
from fos_project.paths import FOS_DATA_DIR

BASE = str(FOS_DATA_DIR)
YEARS = list(range(2002, 2026))

# ============================================================
# STEP 1: LOAD DATA
# ============================================================
print("=" * 60)
print("STEP 1: Loading data...")

embeddings = np.load(f"{BASE}/node_metadata/node_embeddings.npy").astype(np.float32, copy=False)
with open(f"{BASE}/node_metadata/node_id_to_index.json") as f:
    id2idx = json.load(f)
num_nodes = len(id2idx)
nodes_df = pd.read_csv(f"{BASE}/node_metadata/nodes.csv")
print(f"  {num_nodes} nodes, embeddings {embeddings.shape}")

# Load all pair counts: pair_counts[(a,b)][year] = count
pair_counts = defaultdict(lambda: defaultdict(int))
pairs_by_year = defaultdict(set)

for y in YEARS:
    csv_path = f"{BASE}/pair_counts_openalex/{y}/{y}.csv"
    if not os.path.exists(csv_path):
        continue
    df = pd.read_csv(csv_path)
    for src, dst, count in zip(df["src"], df["dst"], df["paper_count"]):
        si, di = id2idx.get(src), id2idx.get(dst)
        if si is not None and di is not None:
            pair = (min(si, di), max(si, di))
            pair_counts[pair][y] = count
            pairs_by_year[y].add(pair)
    print(f"    {y}: {len(pairs_by_year[y]):,} pairs loaded")

print(f"  Total unique pairs: {len(pair_counts):,}")

# ============================================================
# STEP 2: PRE-COMPUTE NODE STATISTICS (fast lookups)
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Pre-computing node statistics per year...")

# node_degree[node][year] = number of unique partners
# node_papers[node][year] = total paper count
node_degree = defaultdict(lambda: defaultdict(int))
node_papers = defaultdict(lambda: defaultdict(int))
# neighbors[node][year] = set of neighbor indices
neighbors = defaultdict(lambda: defaultdict(set))

for y in YEARS:
    for (a, b) in pairs_by_year[y]:
        c = pair_counts[(a, b)][y]
        node_degree[a][y] += 1
        node_degree[b][y] += 1
        node_papers[a][y] += c
        node_papers[b][y] += c
        neighbors[a][y].add(b)
        neighbors[b][y].add(a)

print(f"  Done. Tracked stats for {len(node_degree)} nodes.")

# ============================================================
# STEP 3: FEATURE FUNCTIONS (using pre-computed lookups)
# ============================================================

def pair_history_features(pair, up_to_year):
    """8 features from pair's publication history."""
    history = [pair_counts[pair].get(y, 0) for y in range(2002, up_to_year)]
    if not history:
        return np.zeros(8)

    ct1 = history[-1]
    ct2 = history[-2] if len(history) >= 2 else 0
    s3 = sum(history[-3:])
    s5 = sum(history[-5:])
    recent3 = np.mean(history[-3:]) if len(history) >= 3 else np.mean(history)
    older = np.mean(history[:-3]) if len(history) > 3 else 0
    momentum = recent3 - older
    volatility = float(np.std(history[-5:])) if len(history) >= 2 else 0.0
    # years since last nonzero
    yrs_since = 0
    for i in range(len(history) - 1, -1, -1):
        if history[i] > 0:
            break
        yrs_since += 1
    else:
        yrs_since = len(history)
    ever_seen = 1.0 if any(c > 0 for c in history) else 0.0

    return np.array([ct1, ct2, s3, s5, momentum, volatility, yrs_since, ever_seen])


def neighbor_features(pair, up_to_year):
    """3 features: common neighbors, jaccard, preferential attachment."""
    a, b = pair
    na = set()
    nb = set()
    for y in range(2002, up_to_year):
        na |= neighbors[a].get(y, set())
        nb |= neighbors[b].get(y, set())
    common = len(na & nb)
    union = len(na | nb)
    jaccard = common / union if union > 0 else 0
    pref_attach = len(na) * len(nb)  # preferential attachment
    return np.array([common, jaccard, pref_attach])


def node_features(node, up_to_year):
    """4 features for a single node's popularity trend."""
    degs = [node_degree[node].get(y, 0) for y in range(2002, up_to_year)]
    papers = [node_papers[node].get(y, 0) for y in range(2002, up_to_year)]
    if not degs:
        return np.zeros(4)
    recent_deg = np.mean(degs[-3:]) if len(degs) >= 3 else np.mean(degs)
    overall_deg = np.mean(degs) if degs else 1
    deg_growth = recent_deg / max(overall_deg, 1)
    recent_pap = np.mean(papers[-3:]) if len(papers) >= 3 else np.mean(papers)
    overall_pap = np.mean(papers) if papers else 1
    pap_growth = recent_pap / max(overall_pap, 1)
    return np.array([recent_deg, deg_growth, recent_pap, pap_growth])


def compute_all_features(pair, up_to_year):
    """Full feature vector for a pair: 8 + 3 + 4 + 4 + 1 = 20 dims."""
    a, b = pair
    ph = pair_history_features(pair, up_to_year)
    nf = neighbor_features(pair, up_to_year)
    na = node_features(a, up_to_year)
    nb = node_features(b, up_to_year)
    sem = np.dot(embeddings[a], embeddings[b]) / (
        np.linalg.norm(embeddings[a]) * np.linalg.norm(embeddings[b]) + 1e-10
    )
    return np.concatenate([ph, nf, na, nb, [sem]])


# ============================================================
# STEP 4: BUILD EVAL SETS
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Building evaluation sets...")

train_edges = set()
for y in range(2002, 2016):
    train_edges |= pairs_by_year.get(y, set())

val_new = set()
for y in range(2016, 2021):
    val_new |= pairs_by_year.get(y, set())
val_new -= train_edges

print(f"  Train edges (2002-2015): {len(train_edges):,}")
print(f"  New edges in val (2016-2020): {len(val_new):,}")

# Sample negatives (pairs that never appear in any year)
all_ever = set()
for y in YEARS:
    all_ever |= pairs_by_year.get(y, set())

np.random.seed(42)
neg_samples = []
needed = len(val_new) * 3
nodes_list = list(range(num_nodes))
while len(neg_samples) < needed:
    batch_a = np.random.choice(nodes_list, size=needed * 2)
    batch_b = np.random.choice(nodes_list, size=needed * 2)
    for a, b in zip(batch_a, batch_b):
        if a != b:
            p = (min(a, b), max(a, b))
            if p not in all_ever:
                neg_samples.append(p)
                if len(neg_samples) >= needed:
                    break

print(f"  Negative samples: {len(neg_samples):,}")

# ============================================================
# STEP 5: COMPUTE FEATURES
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Computing features...")

val_pos_list = list(val_new)
all_eval_pairs = val_pos_list + neg_samples
labels = np.array([1] * len(val_pos_list) + [0] * len(neg_samples))

features = []
total = len(all_eval_pairs)
for i, pair in enumerate(all_eval_pairs):
    if (i + 1) % 5000 == 0:
        print(f"    {i+1}/{total} ({100*(i+1)/total:.1f}%)")
    features.append(compute_all_features(pair, 2016))
features = np.array(features)
print(f"  Feature matrix: {features.shape}")

# ============================================================
# STEP 6: SCORING & EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Evaluation...")

# Method 1: Semantic similarity only (baseline)
sem_scores = features[:, -1]

# Method 2: Weighted feature score
# Normalize features
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
feat_norm = scaler.fit_transform(features)

# Weighted combination: emphasize semantic sim, neighbor overlap, momentum
weights = np.zeros(20)
weights[-1] = 0.25   # semantic similarity
weights[8] = 0.15    # common neighbors
weights[9] = 0.15    # jaccard
weights[10] = 0.10   # preferential attachment
weights[4] = 0.10    # momentum
weights[2] = 0.05    # sum last 3
weights[11] = 0.05   # node A degree growth
weights[13] = 0.05   # node A paper growth
weights[15] = 0.05   # node B degree growth
weights[17] = 0.05   # node B paper growth
weighted_scores = feat_norm @ weights

# Method 3: Modified embedding — concat semantic emb + node features, cosine sim
print("  Computing modified embedding scores...")
# Pre-compute all node features
all_node_feat = np.zeros((num_nodes, 4))
for n in range(num_nodes):
    all_node_feat[n] = node_features(n, 2016)
    if (n + 1) % 500 == 0:
        print(f"    node features {n+1}/{num_nodes}")

# Normalize node features
nf_scaler = MinMaxScaler()
all_node_feat_norm = nf_scaler.fit_transform(all_node_feat)

# Concat: [768-dim semantic, 4-dim node features] -> L2 normalize
mod_emb = np.hstack([embeddings, all_node_feat_norm * 5])  # scale up node features
norms = np.linalg.norm(mod_emb, axis=1, keepdims=True)
mod_emb = mod_emb / (norms + 1e-10)

mod_scores = np.array([np.dot(mod_emb[a], mod_emb[b]) for a, b in all_eval_pairs])

# Compute metrics
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

methods = {
    "Semantic similarity only": sem_scores,
    "Weighted feature score": weighted_scores,
    "Modified embeddings": mod_scores,
}

print(f"\n{'Method':<30} {'AUC-ROC':>10} {'Avg-Prec':>10} {'P@100':>8} {'P@500':>8} {'P@1000':>8}")
print("-" * 76)

for name, scores in methods.items():
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    si = np.argsort(-scores)
    p100 = labels[si[:100]].mean()
    p500 = labels[si[:500]].mean()
    p1000 = labels[si[:1000]].mean()
    print(f"{name:<30} {auc:>10.4f} {ap:>10.4f} {p100:>8.4f} {p500:>8.4f} {p1000:>8.4f}")

print("\nDone!")
