"""
====================================================================
  ABLATION STUDY — USER-ITEM RECOMMENDATION SYSTEM
  Components tested:
    1. Collaborative Filtering (CF)
    2. Content-Based Features
    3. Neural Embeddings (MLP)
    4. Popularity Bias Correction
====================================================================

HOW TO RUN
----------
  Step 1: Install dependencies (only once)
    pip install numpy pandas scikit-learn scipy matplotlib

  Step 2: Run this file
    python ablation_study.py

  WHERE to run it:
    - Locally on your PC/laptop (any OS)
    - Google Colab (free, no install needed — just upload this file)
    - Jupyter Notebook (run cell by cell)
    - VS Code with Python extension

  OUTPUT:
    - Printed table of all ablation results
    - ablation_results.csv  → all metrics in a spreadsheet
    - ablation_chart.png    → bar chart of results
====================================================================
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import warnings, time, os
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────
#  STEP 1: GENERATE SYNTHETIC DATASET
#  (MovieLens-style: users, items, ratings 1-5)
# ─────────────────────────────────────────────
print("=" * 60)
print("  ABLATION STUDY — RECOMMENDATION SYSTEM")
print("=" * 60)
print("\n[1/6] Generating synthetic MovieLens-style dataset...")

N_USERS   = 500
N_ITEMS   = 300
N_RATINGS = 20000
N_GENRES  = 10
EMBED_DIM = 20

# True latent factors (ground truth signal)
user_factors = np.random.randn(N_USERS, 5)
item_factors = np.random.randn(N_ITEMS, 5)

# Generate ratings with noise
all_pairs = []
for u in range(N_USERS):
    items_rated = np.random.choice(N_ITEMS, size=np.random.randint(20, 80), replace=False)
    for i in items_rated:
        signal = np.dot(user_factors[u], item_factors[i])
        rating = np.clip(3.0 + signal * 0.5 + np.random.normal(0, 0.6), 1, 5)
        all_pairs.append((u, i, round(rating * 2) / 2))  # round to 0.5 steps

df = pd.DataFrame(all_pairs, columns=["user_id", "item_id", "rating"])
df = df.sample(min(N_RATINGS, len(df)), random_state=42).reset_index(drop=True)

# Item content features (genre one-hot vectors)
item_genres   = np.random.randint(0, 2, size=(N_ITEMS, N_GENRES)).astype(float)
item_genres  /= (item_genres.sum(axis=1, keepdims=True) + 1e-9)

# Item popularity (# of ratings per item)
item_popularity = df.groupby("item_id").size().reindex(range(N_ITEMS), fill_value=0).values.astype(float)
item_pop_norm   = item_popularity / (item_popularity.max() + 1e-9)

print(f"   Users: {N_USERS}, Items: {N_ITEMS}, Ratings: {len(df)}")
print(f"   Rating density: {len(df) / (N_USERS * N_ITEMS) * 100:.1f}%")


# ─────────────────────────────────────────────
#  STEP 2: TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
print("\n[2/6] Splitting train/test (80/20)...")

from sklearn.model_selection import train_test_split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# Cold-start users = users with fewer than 5 ratings in training set
rating_counts = train_df.groupby("user_id").size()
cold_users    = set(rating_counts[rating_counts < 5].index)
cold_test     = test_df[test_df["user_id"].isin(cold_users)]
print(f"   Train: {len(train_df)}, Test: {len(test_df)}, Cold-start test: {len(cold_test)}")


# ─────────────────────────────────────────────
#  STEP 3: BUILD RATING MATRIX + GLOBAL MEAN
# ─────────────────────────────────────────────
R = np.zeros((N_USERS, N_ITEMS))
for _, row in train_df.iterrows():
    R[int(row.user_id), int(row.item_id)] = row.rating

global_mean = train_df["rating"].mean()
user_mean   = train_df.groupby("user_id")["rating"].mean().reindex(range(N_USERS), fill_value=global_mean).values
item_mean   = train_df.groupby("item_id")["rating"].mean().reindex(range(N_ITEMS), fill_value=global_mean).values


# ─────────────────────────────────────────────
#  STEP 4: COMPONENT IMPLEMENTATIONS
# ─────────────────────────────────────────────
print("\n[3/6] Training components...")

# --- A. COLLABORATIVE FILTERING (SVD-based Matrix Factorization) ---
def train_cf(R, k=20):
    R_centered = R.copy()
    R_centered[R_centered == 0] = global_mean
    U, sigma, Vt = svds(csr_matrix(R_centered), k=k)
    return U, sigma, Vt

print("   Training CF (SVD)...", end=" ")
t0 = time.time()
U_cf, sigma_cf, Vt_cf = train_cf(R)
R_cf = np.dot(U_cf, np.dot(np.diag(sigma_cf), Vt_cf))
print(f"done ({time.time()-t0:.1f}s)")


# --- B. CONTENT-BASED: user profile = avg genre vector of rated items ---
def build_content_profiles(train_df, item_genres):
    user_profiles = np.zeros((N_USERS, N_GENRES))
    for uid, group in train_df.groupby("user_id"):
        rated_items = group["item_id"].values.astype(int)
        user_profiles[uid] = item_genres[rated_items].mean(axis=0)
    return normalize(user_profiles, norm="l2")

print("   Building content profiles...", end=" ")
t0 = time.time()
user_profiles = build_content_profiles(train_df, item_genres)
R_content = user_profiles @ item_genres.T   # cosine-like similarity scores
R_content = R_content * (5 - 1) + 1        # scale to [1, 5]
print(f"done ({time.time()-t0:.1f}s)")


# --- C. NEURAL EMBEDDINGS (simple MLP with learned user/item embeddings) ---
def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

def train_neural_embeddings(train_df, embed_dim=EMBED_DIM, epochs=15, lr=0.005):
    UE = np.random.randn(N_USERS, embed_dim) * 0.1
    IE = np.random.randn(N_ITEMS, embed_dim) * 0.1
    UB = np.zeros(N_USERS)
    IB = np.zeros(N_ITEMS)

    rows = train_df[["user_id","item_id","rating"]].values
    idx  = np.arange(len(rows))

    for epoch in range(epochs):
        np.random.shuffle(idx)
        total_loss = 0
        for i in idx:
            u, it, r = int(rows[i,0]), int(rows[i,1]), rows[i,2]
            pred = np.dot(UE[u], IE[it]) + UB[u] + IB[it] + global_mean
            pred = np.clip(pred, 1, 5)
            err  = r - pred
            UE[u]  += lr * (err * IE[it] - 0.01 * UE[u])
            IE[it] += lr * (err * UE[u]  - 0.01 * IE[it])
            UB[u]  += lr * (err - 0.01 * UB[u])
            IB[it] += lr * (err - 0.01 * IB[it])
            total_loss += err ** 2
    return UE, IE, UB, IB

print("   Training neural embeddings (MLP)...", end=" ")
t0 = time.time()
UE, IE, UB, IB = train_neural_embeddings(train_df)
def predict_neural(u, i):
    return float(np.clip(np.dot(UE[u], IE[i]) + UB[u] + IB[i] + global_mean, 1, 5))
print(f"done ({time.time()-t0:.1f}s)")


# --- D. POPULARITY BIAS CORRECTION ---
def popularity_weight(item_id):
    """Inverse frequency weight: down-weight popular items."""
    pop = item_pop_norm[item_id]
    return 1.0 / (1.0 + pop * 2.0)


# ─────────────────────────────────────────────
#  STEP 5: PREDICTION FUNCTION (configurable)
# ─────────────────────────────────────────────
def predict_rating(u, i, use_cf, use_content, use_neural, use_pop_corr):
    u, i = int(u), int(i)
    scores, weights = [], []

    if use_cf:
        scores.append(np.clip(R_cf[u, i], 1, 5))
        weights.append(0.45)

    if use_neural:
        scores.append(predict_neural(u, i))
        weights.append(0.35)

    if use_content:
        scores.append(np.clip(R_content[u, i], 1, 5))
        weights.append(0.15)

    if not scores:
        scores  = [item_mean[i]]
        weights = [1.0]

    # Normalize weights
    total  = sum(weights)
    pred   = sum(s * w for s, w in zip(scores, weights)) / total

    # Popularity bias correction: blend toward user mean for popular items
    if use_pop_corr:
        pw   = popularity_weight(i)
        pred = pw * pred + (1 - pw) * user_mean[u]

    return float(np.clip(pred, 1, 5))


# ─────────────────────────────────────────────
#  STEP 6: EVALUATE ALL ABLATION CONFIGS
# ─────────────────────────────────────────────
print("\n[4/6] Running ablation experiments...")

def precision_recall_ndcg_at_k(test_df, config, k=10):
    """Compute Precision@K, Recall@K, NDCG@K per user, then average."""
    prec_list, rec_list, ndcg_list = [], [], []

    for uid, group in test_df.groupby("user_id"):
        relevant = set(group[group["rating"] >= 4]["item_id"].values)
        if not relevant:
            continue

        # Score all items not in training for this user
        train_items = set(train_df[train_df["user_id"] == uid]["item_id"].values)
        cands = [i for i in range(N_ITEMS) if i not in train_items]
        if len(cands) < k:
            continue

        preds = [(i, predict_rating(uid, i, **config)) for i in cands]
        preds.sort(key=lambda x: -x[1])
        top_k = [p[0] for p in preds[:k]]

        hits  = [1 if item in relevant else 0 for item in top_k]
        prec  = sum(hits) / k
        rec   = sum(hits) / len(relevant)

        # DCG / IDCG
        dcg  = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(relevant), k)))
        ndcg = dcg / idcg if idcg > 0 else 0

        prec_list.append(prec)
        rec_list.append(rec)
        ndcg_list.append(ndcg)

    return (
        np.mean(prec_list) if prec_list else 0,
        np.mean(rec_list)  if rec_list  else 0,
        np.mean(ndcg_list) if ndcg_list else 0,
    )

ABLATION_CONFIGS = [
    {"name": "Full model (CF + Content + Neural + Pop.corr)",
     "use_cf": True,  "use_content": True,  "use_neural": True,  "use_pop_corr": True},
    {"name": "w/o Popularity bias correction",
     "use_cf": True,  "use_content": True,  "use_neural": True,  "use_pop_corr": False},
    {"name": "w/o Content-based features",
     "use_cf": True,  "use_content": False, "use_neural": True,  "use_pop_corr": True},
    {"name": "w/o Neural embeddings",
     "use_cf": True,  "use_content": True,  "use_neural": False, "use_pop_corr": True},
    {"name": "w/o Collaborative filtering",
     "use_cf": False, "use_content": True,  "use_neural": True,  "use_pop_corr": True},
    {"name": "CF + Content only",
     "use_cf": True,  "use_content": True,  "use_neural": False, "use_pop_corr": False},
    {"name": "CF only",
     "use_cf": True,  "use_content": False, "use_neural": False, "use_pop_corr": False},
    {"name": "Popularity baseline",
     "use_cf": False, "use_content": False, "use_neural": False, "use_pop_corr": False},
]

results = []
for cfg in ABLATION_CONFIGS:
    name  = cfg["name"]
    flags = {k: v for k, v in cfg.items() if k != "name"}

    print(f"   Evaluating: {name[:50]:<50}", end=" ")
    t0 = time.time()

    # RMSE on full test set
    y_true, y_pred = [], []
    for _, row in test_df.iterrows():
        y_true.append(row.rating)
        y_pred.append(predict_rating(row.user_id, row.item_id, **flags))
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Cold-start RMSE
    if len(cold_test) > 0:
        cs_true, cs_pred = [], []
        for _, row in cold_test.iterrows():
            cs_true.append(row.rating)
            cs_pred.append(predict_rating(row.user_id, row.item_id, **flags))
        cold_rmse = np.sqrt(mean_squared_error(cs_true, cs_pred))
    else:
        cold_rmse = rmse

    # Ranking metrics (sample 80 users for speed)
    sample_users = test_df["user_id"].unique()
    sample_users = np.random.choice(sample_users, size=min(80, len(sample_users)), replace=False)
    test_sample  = test_df[test_df["user_id"].isin(sample_users)]
    prec, rec, ndcg = precision_recall_ndcg_at_k(test_sample, flags, k=10)

    results.append({
        "Configuration": name,
        "CF":       "✓" if flags["use_cf"]        else "—",
        "Content":  "✓" if flags["use_content"]   else "—",
        "Neural":   "✓" if flags["use_neural"]     else "—",
        "Pop.Corr": "✓" if flags["use_pop_corr"]  else "—",
        "RMSE":          round(rmse,      4),
        "Precision@10":  round(prec,      4),
        "Recall@10":     round(rec,       4),
        "NDCG@10":       round(ndcg,      4),
        "Cold-start RMSE": round(cold_rmse, 4),
    })
    print(f"RMSE={rmse:.4f}  NDCG={ndcg:.4f}  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────
#  STEP 7: PRINT RESULTS TABLE
# ─────────────────────────────────────────────
print("\n[5/6] Results\n")
results_df = pd.DataFrame(results)

print(results_df[["Configuration","RMSE","Precision@10","Recall@10","NDCG@10","Cold-start RMSE"]].to_string(index=False))

# Component contribution
full   = results[0]
base   = results[-1]
print("\n── Component contributions (RMSE reduction vs baseline) ──")
for i, cfg in enumerate(ABLATION_CONFIGS[1:-1]):  # skip full and baseline
    ablated = results[i + 1]
    impact  = round(ablated["RMSE"] - full["RMSE"], 4)
    comp    = cfg["name"].replace("w/o ", "")
    print(f"   Remove {comp:<35}  RMSE impact: +{impact:.4f}")

print(f"\n   Full model RMSE:   {full['RMSE']}")
print(f"   Baseline RMSE:     {base['RMSE']}")
print(f"   Total gain:        {round(base['RMSE'] - full['RMSE'], 4)}")


# ─────────────────────────────────────────────
#  STEP 8: SAVE CSV + PLOT
# ─────────────────────────────────────────────
print("\n[6/6] Saving outputs...")
results_df.to_csv("ablation_results.csv", index=False)
print("   Saved → ablation_results.csv")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Ablation Study — Recommendation System", fontsize=14, fontweight="bold", y=1.01)

    names_short = [
        "Full model", "w/o Pop.Corr", "w/o Content",
        "w/o Neural", "w/o CF", "CF+Content", "CF only", "Baseline"
    ]
    rmse_vals = [r["RMSE"]     for r in results]
    ndcg_vals = [r["NDCG@10"]  for r in results]
    prec_vals = [r["Precision@10"] for r in results]
    cold_vals = [r["Cold-start RMSE"] for r in results]

    palette = ["#3266ad" if i == 0 else "#bbb" for i in range(len(results))]
    palette[0] = "#3266ad"

    # Plot 1: RMSE (lower is better)
    ax1 = axes[0]
    bars = ax1.barh(names_short[::-1], rmse_vals[::-1], color=palette[::-1], edgecolor="none", height=0.55)
    ax1.set_xlabel("RMSE (lower = better)", fontsize=11)
    ax1.set_title("RMSE by configuration", fontsize=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, val in zip(bars, rmse_vals[::-1]):
        ax1.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                 f"{val:.4f}", va="center", fontsize=9)

    # Plot 2: NDCG + Precision grouped
    ax2 = axes[1]
    x    = np.arange(len(names_short))
    w    = 0.35
    c1   = ax2.bar(x - w/2, ndcg_vals, w, label="NDCG@10",       color="#3266ad", alpha=0.85)
    c2   = ax2.bar(x + w/2, prec_vals, w, label="Precision@10",  color="#5DCAA5", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names_short, rotation=35, ha="right", fontsize=9)
    ax2.set_ylabel("Score (higher = better)", fontsize=11)
    ax2.set_title("Ranking metrics by configuration", fontsize=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("ablation_chart.png", dpi=150, bbox_inches="tight")
    print("   Saved → ablation_chart.png")
    plt.close()
except Exception as e:
    print(f"   Chart skipped: {e}")

print("\n" + "=" * 60)
print("  DONE! Check ablation_results.csv and ablation_chart.png")
print("=" * 60)
