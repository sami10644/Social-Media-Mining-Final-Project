"""
STEP 2: Feature Engineering
============================
Precompute all features and save to disk:
- Node-level stats per year (degree, papers, neighbors)
- Pair history features
- Neighbor/structural features
- Modified embeddings
"""

import os, json, pickle, numpy as np, pandas as pd
from collections import defaultdict
from sklearn.preprocessing import MinMaxScaler
from fos_project.paths import FOS_DATA_DIR, RESULTS_DATA_DIR, ensure_results_dirs

BASE = str(FOS_DATA_DIR)
OUT = str(RESULTS_DATA_DIR)
YEARS = list(range(2002, 2026))

ensure_results_dirs()

# ── Load data ────────────────────────────────────────────────
print("Loading data...")
embeddings = np.load(f"{BASE}/node_metadata/node_embeddings.npy").astype(np.float32, copy=False)
with open(f"{BASE}/node_metadata/node_id_to_index.json") as f:
    id2idx = json.load(f)
nodes_df = pd.read_csv(f"{BASE}/node_metadata/nodes.csv")
num_nodes = len(id2idx)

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
print(f"  {num_nodes} nodes, {len(pair_counts):,} pairs loaded")

# ── 2.1 Precompute node stats per year ──────────────────────
print("\n2.1 Precomputing node stats per year...")
# node_degree[y][node] = degree in year y
# node_papers[y][node] = total papers in year y
# node_neighbors[y][node] = set of neighbor indices
node_degree = {y: defaultdict(int) for y in YEARS}
node_papers = {y: defaultdict(int) for y in YEARS}
node_neighbors = {y: defaultdict(set) for y in YEARS}

for y in YEARS:
    for (a, b) in pairs_by_year[y]:
        c = pair_counts[(a, b)][y]
        node_degree[y][a] += 1
        node_degree[y][b] += 1
        node_papers[y][a] += c
        node_papers[y][b] += c
        node_neighbors[y][a].add(b)
        node_neighbors[y][b].add(a)
print("  Done.")

# ── 2.2 Build evaluation sets ───────────────────────────────
print("\n2.2 Building evaluation sets...")

train_edges = set()
for y in range(2002, 2016):
    train_edges |= pairs_by_year.get(y, set())

val_edges = set()
for y in range(2016, 2021):
    val_edges |= pairs_by_year.get(y, set())
val_new_edges = val_edges - train_edges

train_val_edges = train_edges | val_edges
test_edges = set()
for y in range(2021, 2026):
    test_edges |= pairs_by_year.get(y, set())
test_new_edges = test_edges - train_val_edges

all_ever = set()
for y in YEARS:
    all_ever |= pairs_by_year.get(y, set())

print(f"  Train: {len(train_edges):,}, Val new: {len(val_new_edges):,}, Test new: {len(test_new_edges):,}")

# Sample negatives
np.random.seed(42)
nodes_list = list(range(num_nodes))

def sample_negatives(existing_edges, n_needed):
    negs = set()
    while len(negs) < n_needed:
        batch_a = np.random.choice(nodes_list, size=n_needed * 2)
        batch_b = np.random.choice(nodes_list, size=n_needed * 2)
        for a, b in zip(batch_a, batch_b):
            if a != b:
                p = (min(a, b), max(a, b))
                if p not in all_ever:
                    negs.add(p)
                    if len(negs) >= n_needed:
                        break
    return list(negs)

val_neg = sample_negatives(all_ever, len(val_new_edges) * 3)
test_neg = sample_negatives(all_ever, len(test_new_edges) * 3)
print(f"  Val negatives: {len(val_neg):,}, Test negatives: {len(test_neg):,}")

# ── 2.3 Feature computation functions ───────────────────────
print("\n2.3 Computing features...")

FEATURE_NAMES = [
    # Pair history (8)
    "count_t1", "count_t2", "sum_last3", "sum_last5",
    "momentum", "volatility", "years_since_active", "ever_seen",
    # Neighbor/structural (5)
    "common_neighbors", "jaccard", "pref_attachment",
    "adamic_adar", "resource_alloc",
    # Node A features (4)
    "nodeA_recent_degree", "nodeA_degree_growth",
    "nodeA_recent_papers", "nodeA_paper_growth",
    # Node B features (4)
    "nodeB_recent_degree", "nodeB_degree_growth",
    "nodeB_recent_papers", "nodeB_paper_growth",
    # Semantic (1)
    "semantic_cosine_sim",
]


def pair_history_features(pair, up_to_year):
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
    a, b = pair
    na = set()
    nb = set()
    for y in range(2002, up_to_year):
        na |= node_neighbors[y].get(a, set())
        nb |= node_neighbors[y].get(b, set())

    common = na & nb
    union = na | nb
    n_common = len(common)
    jaccard = n_common / len(union) if union else 0
    pref_attach = len(na) * len(nb)

    # Adamic-Adar index: sum 1/log(degree(z)) for z in common neighbors
    # Use cumulative degree
    adamic_adar = 0.0
    resource_alloc = 0.0
    for z in common:
        # cumulative degree of z
        deg_z = 0
        for y in range(2002, up_to_year):
            deg_z += node_degree[y].get(z, 0)
        avg_deg = deg_z / max(up_to_year - 2002, 1)
        if avg_deg > 1:
            adamic_adar += 1.0 / np.log(avg_deg)
        if avg_deg > 0:
            resource_alloc += 1.0 / avg_deg

    return np.array([n_common, jaccard, pref_attach, adamic_adar, resource_alloc])


def node_features_vec(node, up_to_year):
    degs = [node_degree[y].get(node, 0) for y in range(2002, up_to_year)]
    papers = [node_papers[y].get(node, 0) for y in range(2002, up_to_year)]
    if not degs:
        return np.zeros(4)
    recent_deg = np.mean(degs[-3:]) if len(degs) >= 3 else np.mean(degs)
    overall_deg = np.mean(degs) if degs else 1
    deg_growth = recent_deg / max(overall_deg, 1)
    recent_pap = np.mean(papers[-3:]) if len(papers) >= 3 else np.mean(papers)
    overall_pap = np.mean(papers) if papers else 1
    pap_growth = recent_pap / max(overall_pap, 1)
    return np.array([recent_deg, deg_growth, recent_pap, pap_growth])


def semantic_sim(a, b):
    na = np.linalg.norm(embeddings[a])
    nb = np.linalg.norm(embeddings[b])
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(embeddings[a], embeddings[b]) / (na * nb))


def compute_features(pair, up_to_year):
    a, b = pair
    ph = pair_history_features(pair, up_to_year)
    nf = neighbor_features(pair, up_to_year)
    na = node_features_vec(a, up_to_year)
    nb = node_features_vec(b, up_to_year)
    ss = semantic_sim(a, b)
    return np.concatenate([ph, nf, na, nb, [ss]])


def compute_features_batch(pairs, up_to_year, label=""):
    features = []
    total = len(pairs)
    for i, pair in enumerate(pairs):
        if (i + 1) % 5000 == 0:
            print(f"    {label} {i+1}/{total} ({100*(i+1)/total:.1f}%)")
        features.append(compute_features(pair, up_to_year))
    return np.array(features)


# Compute validation features
print("  Computing validation features (target year = 2016)...")
val_pos_list = list(val_new_edges)
val_pairs = val_pos_list + val_neg
val_labels = np.array([1] * len(val_pos_list) + [0] * len(val_neg))
val_features = compute_features_batch(val_pairs, 2016, label="val")
print(f"  Val feature matrix: {val_features.shape}")

# Compute test features
print("\n  Computing test features (target year = 2021)...")
test_pos_list = list(test_new_edges)
test_pairs = test_pos_list + test_neg
test_labels = np.array([1] * len(test_pos_list) + [0] * len(test_neg))
test_features = compute_features_batch(test_pairs, 2021, label="test")
print(f"  Test feature matrix: {test_features.shape}")

# ── 2.4 Precompute node-level features for all nodes ────────
print("\n2.4 Precomputing node-level features for embedding modification...")

node_feat_2016 = np.zeros((num_nodes, 4))
node_feat_2021 = np.zeros((num_nodes, 4))
for n in range(num_nodes):
    node_feat_2016[n] = node_features_vec(n, 2016)
    node_feat_2021[n] = node_features_vec(n, 2021)
    if (n + 1) % 1000 == 0:
        print(f"    {n+1}/{num_nodes}")
print("  Done.")

# ── 2.5 Save everything ─────────────────────────────────────
print("\n2.5 Saving to disk...")
save_data = {
    "val_pairs": val_pairs,
    "val_labels": val_labels,
    "val_features": val_features,
    "test_pairs": test_pairs,
    "test_labels": test_labels,
    "test_features": test_features,
    "feature_names": FEATURE_NAMES,
    "node_feat_2016": node_feat_2016,
    "node_feat_2021": node_feat_2021,
    "train_edges": train_edges,
    "val_new_edges": val_new_edges,
    "test_new_edges": test_new_edges,
}

with open(f"{OUT}/features.pkl", "wb") as f:
    pickle.dump(save_data, f)

print(f"  Saved to {OUT}/features.pkl")
print(f"  File size: {os.path.getsize(f'{OUT}/features.pkl') / 1e6:.1f} MB")
print(f"\n  Feature names ({len(FEATURE_NAMES)}):")
for i, name in enumerate(FEATURE_NAMES):
    print(f"    [{i:2d}] {name}")

print("\n✓ Step 2 complete.")
