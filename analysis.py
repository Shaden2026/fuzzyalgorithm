"""
Genetic Fuzzy Algorithm for E-Commerce Product Recommendations
=================================================================
Reference: Ji, Y., Chen, L., & Xiong, R. (2024).
"Optimization of E-commerce Product Recommendation Algorithm Based on User Behavior"
DOI: https://doi.org/10.12694/scpe.v25i5.3072

Dataset: HW_Data_S25
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────
DATA_DIR = Path("data")

users    = pd.read_excel(DATA_DIR / "users.xlsx")
products = pd.read_excel(DATA_DIR / "products.xlsx")
ratings  = pd.read_excel(DATA_DIR / "ratings.xlsx")
behavior = pd.read_excel(DATA_DIR / "behavior_15500.xlsx")

print(f"✓ Users: {len(users):,}  Products: {len(products):,}")
print(f"✓ Ratings: {len(ratings):,}  Behavior: {len(behavior):,}")

# ─────────────────────────────────────────────
# 2. INTERACTION SCORE MATRIX
# ─────────────────────────────────────────────
# Score formula from the paper concept:
# S = viewed×0.2 + clicked×0.5 + purchased×1.0 + rating_normalized

behavior_scores = behavior.copy()
behavior_scores["behavior_score"] = (
    behavior_scores["viewed"]    * 0.2 +
    behavior_scores["clicked"]   * 0.5 +
    behavior_scores["purchased"] * 1.0
)

ratings_norm = ratings.copy()
ratings_norm["rating_norm"] = (ratings_norm["rating"] - 1) / 4  # normalize 0-1

all_interactions = behavior_scores.merge(
    ratings_norm[["user_id", "product_id", "rating_norm"]],
    on=["user_id", "product_id"], how="left"
)
all_interactions["rating_norm"] = all_interactions["rating_norm"].fillna(0.5)
all_interactions["total_score"] = (
    all_interactions["behavior_score"] + all_interactions["rating_norm"]
)

# ─────────────────────────────────────────────
# 3. FUZZY CLUSTERING (Fuzzy B-means style)
# ─────────────────────────────────────────────
def fuzzy_membership(value: float, centers: list, sigma: float = 15.0) -> np.ndarray:
    """Gaussian fuzzy membership function."""
    memberships = np.exp(-((value - np.array(centers)) ** 2) / (2 * sigma ** 2))
    return memberships / memberships.sum()

# Cluster centers
AGE_CENTERS      = [25, 40, 55]   # Young, Middle, Senior
PURCHASE_CENTERS = [0.1, 0.35, 0.7]  # Low, Medium, High engager
CLUSTER_NAMES    = ["Young Explorer", "Active Shopper", "Premium Buyer"]
CLUSTER_COLORS   = ["#6366f1", "#f59e0b", "#10b981"]

# User statistics
user_stats = all_interactions.groupby("user_id").agg(
    avg_score      = ("total_score", "mean"),
    purchase_rate  = ("purchased",   "mean"),
    n_interactions = ("product_id",  "count")
).reset_index()

user_cat = all_interactions.merge(products[["product_id", "category"]], on="product_id", how="left")
top_cat = (
    user_cat.groupby(["user_id", "category"])["total_score"]
    .sum().reset_index()
    .loc[lambda df: df.groupby("user_id")["total_score"].transform("max") == df["total_score"]]
    [["user_id", "category"]].drop_duplicates("user_id")
    .rename(columns={"category": "fav_category"})
)

user_stats = (
    user_stats
    .merge(users[["user_id", "age", "country"]], on="user_id", how="left")
    .merge(top_cat, on="user_id", how="left")
)

# Assign fuzzy clusters
def assign_cluster(row):
    age = row["age"] if pd.notna(row["age"]) else 40
    pr  = row["purchase_rate"]
    age_mem = fuzzy_membership(age, AGE_CENTERS, sigma=12)
    pur_mem = fuzzy_membership(pr, PURCHASE_CENTERS, sigma=0.2)
    combined = (age_mem + pur_mem) / 2
    return int(np.argmax(combined))

user_stats["cluster"] = user_stats.apply(assign_cluster, axis=1)
print("\n✓ Fuzzy Clustering complete:")
for i, name in enumerate(CLUSTER_NAMES):
    n = (user_stats["cluster"] == i).sum()
    print(f"  Cluster {i} [{name}]: {n} users")

# ─────────────────────────────────────────────
# 4. GENETIC ALGORITHM
# ─────────────────────────────────────────────
def compute_fitness(
    cluster_id: int,
    chromosome: list,
    interactions: pd.DataFrame,
    cluster_df: pd.DataFrame,
    products_df: pd.DataFrame
) -> float:
    """Evaluate fitness of a recommendation set for a cluster."""
    cluster_users = cluster_df.loc[cluster_df["cluster"] == cluster_id, "user_id"].tolist()
    cluster_ints  = interactions[interactions["user_id"].isin(cluster_users)]

    scores = []
    for pid in chromosome:
        prod_data = cluster_ints[cluster_ints["product_id"] == pid]
        if len(prod_data) > 0:
            scores.append(prod_data["total_score"].mean())
        else:
            # Fall back to category-level average
            cat = products_df.loc[products_df["product_id"] == pid, "category"].values
            if len(cat):
                cat_pids = products_df.loc[products_df["category"] == cat[0], "product_id"].tolist()
                cat_data = cluster_ints[cluster_ints["product_id"].isin(cat_pids)]
                scores.append(cat_data["total_score"].mean() if len(cat_data) else 0.5)
            else:
                scores.append(0.5)
    return np.mean(scores) if scores else 0.0


def genetic_algorithm(
    cluster_id: int,
    interactions: pd.DataFrame,
    cluster_df: pd.DataFrame,
    products_df: pd.DataFrame,
    n_recs: int = 6,
    pop_size: int = 30,
    n_generations: int = 40,
    mutation_rate: float = 0.1,
    seed: int = 42
) -> tuple[list, list, float]:
    """Run GA to find optimal product recommendations."""
    rng = np.random.default_rng(seed)
    all_pids = products_df["product_id"].tolist()

    # Initialize population
    population = [
        rng.choice(all_pids, n_recs, replace=False).tolist()
        for _ in range(pop_size)
    ]
    fitness_history = []

    for gen in range(n_generations):
        fitness = [compute_fitness(cluster_id, ind, interactions, cluster_df, products_df)
                   for ind in population]
        fitness_history.append(max(fitness))

        # Elitist selection (top 50%)
        sorted_idx = np.argsort(fitness)[::-1]
        survivors  = [population[i] for i in sorted_idx[:pop_size // 2]]

        # Crossover
        offspring = []
        for _ in range(pop_size // 2):
            p1_idx, p2_idx = rng.choice(len(survivors), 2, replace=False)
            p1, p2 = survivors[p1_idx], survivors[p2_idx]
            cut   = int(rng.integers(1, n_recs))
            child = p1[:cut] + [x for x in p2 if x not in p1[:cut]]
            child = child[:n_recs]
            while len(child) < n_recs:
                gene = int(rng.choice(all_pids))
                if gene not in child:
                    child.append(gene)
            offspring.append(child)

        # Mutation
        for ind in offspring:
            if rng.random() < mutation_rate:
                idx  = int(rng.integers(0, n_recs))
                gene = int(rng.choice(all_pids))
                ind[idx] = gene

        population = survivors + offspring

    # Best solution
    final_fitness = [compute_fitness(cluster_id, ind, interactions, cluster_df, products_df)
                     for ind in population]
    best_idx = int(np.argmax(final_fitness))
    return population[best_idx], fitness_history, max(final_fitness)


print("\n⏳ Running Genetic Algorithm optimization...")
ga_results = {}
for cid in range(3):
    best, hist, score = genetic_algorithm(
        cid, all_interactions, user_stats, products,
        n_recs=6, pop_size=30, n_generations=40
    )
    ga_results[cid] = {"recommendations": best, "fitness_history": hist, "best_fitness": score}
    print(f"  ✓ Cluster {cid} [{CLUSTER_NAMES[cid]}]: fitness={score:.4f}")

# ─────────────────────────────────────────────
# 5. BUILD OUTPUT JSON
# ─────────────────────────────────────────────
def get_rec_details(pids, products_df, interactions, cluster_users):
    cluster_ints = interactions[interactions["user_id"].isin(cluster_users)]
    details = []
    for pid in pids:
        prod = products_df[products_df["product_id"] == pid]
        if prod.empty:
            continue
        p = prod.iloc[0]
        pd_data  = cluster_ints[cluster_ints["product_id"] == pid]
        rat_data = ratings[ratings["product_id"] == pid]
        avg_r    = float(rat_data["rating"].mean()) if len(rat_data) else 3.0
        details.append({
            "product_id":       int(pid),
            "category":         str(p["category"]),
            "price":            int(p["price"]),
            "avg_rating":       round(avg_r, 2),
            "cluster_views":    int(pd_data["viewed"].sum()),
            "cluster_purchases":int(pd_data["purchased"].sum()),
            "engagement_score": round(float(pd_data["total_score"].mean())
                                      if len(pd_data) else 0.5, 3)
        })
    return details


output = {
    "summary": {
        "total_users":       int(len(users)),
        "total_products":    int(len(products)),
        "total_ratings":     int(len(ratings)),
        "total_behaviors":   int(len(behavior)),
        "categories":        products["category"].unique().tolist(),
        "countries":         users["country"].value_counts().to_dict(),
        "avg_rating":        round(float(ratings["rating"].mean()), 2),
        "click_through_rate":round(float(behavior["clicked"].sum() / behavior["viewed"].sum()), 4),
        "purchase_rate":     round(float(behavior["purchased"].sum() / behavior["viewed"].sum()), 4),
    },
    "clusters": [],
    "category_stats": {}
}

for cid in range(3):
    cl = user_stats[user_stats["cluster"] == cid]
    cluster_users = cl["user_id"].tolist()
    recs = get_rec_details(ga_results[cid]["recommendations"], products, all_interactions, cluster_users)

    output["clusters"].append({
        "id":               cid,
        "name":             CLUSTER_NAMES[cid],
        "color":            CLUSTER_COLORS[cid],
        "user_count":       len(cluster_users),
        "avg_age":          round(float(cl["age"].mean()), 1),
        "avg_purchase_rate":round(float(cl["purchase_rate"].mean()), 3),
        "top_countries":    cl["country"].value_counts().head(5).to_dict(),
        "fav_categories":   cl["fav_category"].value_counts().to_dict(),
        "recommendations":  recs,
        "fitness_history":  [round(f, 4) for f in ga_results[cid]["fitness_history"]],
        "best_fitness":     round(float(ga_results[cid]["best_fitness"]), 4),
    })

for cat in products["category"].unique():
    cat_pids = products[products["category"] == cat]["product_id"].tolist()
    cat_beh  = behavior[behavior["product_id"].isin(cat_pids)]
    cat_rat  = ratings[ratings["product_id"].isin(cat_pids)]
    output["category_stats"][cat] = {
        "product_count":  len(cat_pids),
        "total_views":    int(cat_beh["viewed"].sum()),
        "total_purchases":int(cat_beh["purchased"].sum()),
        "avg_rating":     round(float(cat_rat["rating"].mean()), 2) if len(cat_rat) else 0,
        "avg_price":      round(float(products[products["category"] == cat]["price"].mean()), 0),
    }

Path("output").mkdir(exist_ok=True)
with open("output/app_data.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\n✅ Done! Results saved to output/app_data.json")
print(f"   Open index.html in your browser to view the dashboard.")
