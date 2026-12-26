"""Vegetable Recommender System using Hybrid Content-Based Filtering (TF-IDF + Nutritional Cosine Similarity)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid", palette="deep")

NUTRITION_COLS = ["calories_kcal", "protein_g", "fiber_g", "vitamin_c_mg", "iron_mg", "potassium_mg"]


class VegetableContentRecommender:
    def __init__(self, df: pd.DataFrame, text_weight: float = 0.75) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.text_weight = float(text_weight)
        self.nutr_weight = 1.0 - self.text_weight

        self.df["soup"] = (
            (self.df["category"] + " ") * 3
            + self.df["season"] + " "
            + self.df["color"] + " "
            + (self.df["taste_profile"] + " ") * 2
            + self.df["texture"] + " "
            + (self.df["cooking_methods"] + " ") * 2
            + self.df["cuisine_tags"] + " "
            + self.df["description"]
        )

        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.text_matrix = self.tfidf.fit_transform(self.df["soup"])

        self.scaler = StandardScaler()
        self.nutr_matrix = self.scaler.fit_transform(self.df[NUTRITION_COLS])

        # Align both similarity matrices strictly onto [0, 1]
        self.text_sim = np.clip(cosine_similarity(self.text_matrix), 0.0, 1.0)
        self.nutr_sim = np.clip(0.5 * (cosine_similarity(self.nutr_matrix) + 1.0), 0.0, 1.0)
        self.hybrid_sim = self.text_weight * self.text_sim + self.nutr_weight * self.nutr_sim

    def recommend_by_vegetable(
        self,
        vegetable_name: str,
        top_n: int = 5,
        max_calories: float | None = None,
        season: str | None = None,
    ) -> pd.DataFrame:
        matches = self.df.index[self.df["name"].str.lower() == vegetable_name.strip().lower()].tolist()
        if not matches:
            raise ValueError(f"Vegetable '{vegetable_name}' not found in catalog.")
        idx = matches[0]
        scores = self.hybrid_sim[idx].copy()

        candidates = self.df.copy()
        candidates["similarity_score"] = np.round(scores, 4)
        candidates = candidates.drop(index=idx)

        if max_calories is not None:
            candidates = candidates[candidates["calories_kcal"] <= max_calories]
        if season is not None:
            candidates = candidates[candidates["season"].str.lower() == season.lower()]

        return (
            candidates.sort_values("similarity_score", ascending=False)
            .head(top_n)[["name", "category", "season", "taste_profile", "cooking_methods", "calories_kcal", "fiber_g", "similarity_score"]]
            .reset_index(drop=True)
        )

    def recommend_by_query(self, query_text: str, top_n: int = 5) -> pd.DataFrame:
        q_vec = self.tfidf.transform([query_text])
        q_sim = cosine_similarity(q_vec, self.text_matrix).ravel()
        candidates = self.df.copy()
        candidates["similarity_score"] = np.round(q_sim, 4)
        return (
            candidates.sort_values("similarity_score", ascending=False)
            .head(top_n)[["name", "category", "season", "taste_profile", "cooking_methods", "calories_kcal", "fiber_g", "similarity_score"]]
            .reset_index(drop=True)
        )

    def evaluate_recommendations(self, k: int = 5) -> dict[str, Any]:
        cat_counts = self.df["category"].value_counts().to_dict()
        cat_hit_rates = []
        cat_norm_precisions = []
        tag_overlaps = []
        all_recommended = set()
        diversities = []

        for i in range(len(self.df)):
            scores = self.hybrid_sim[i].copy()
            scores[i] = -1.0
            top_idx = np.argsort(scores)[::-1][:k]
            all_recommended.update(top_idx.tolist())

            src_cat = self.df.loc[i, "category"]
            peers_avail = cat_counts[src_cat] - 1
            rec_cats = self.df.loc[top_idx, "category"]
            n_same = int((rec_cats == src_cat).sum())
            if peers_avail > 0:
                cat_hit_rates.append(1.0 if n_same > 0 else 0.0)
                cat_norm_precisions.append(n_same / min(k, peers_avail))

            src_tags = set((self.df.loc[i, "taste_profile"] + " " + self.df.loc[i, "cooking_methods"]).split())
            overlaps = []
            for j in top_idx:
                rec_tags = set((self.df.loc[j, "taste_profile"] + " " + self.df.loc[j, "cooking_methods"]).split())
                overlaps.append(len(src_tags & rec_tags) / max(len(src_tags | rec_tags), 1))
            tag_overlaps.append(float(np.mean(overlaps)))

            sub_sim = self.hybrid_sim[np.ix_(top_idx, top_idx)]
            triu = sub_sim[np.triu_indices(k, k=1)]
            diversities.append(float(1.0 - np.mean(triu)))

        return {
            f"category_hit_rate_at_{k}": round(float(np.mean(cat_hit_rates)), 4),
            f"category_norm_precision_at_{k}": round(float(np.mean(cat_norm_precisions)), 4),
            f"culinary_jaccard_at_{k}": round(float(np.mean(tag_overlaps)), 4),
            f"intra_list_diversity_at_{k}": round(float(np.mean(diversities)), 4),
            f"catalog_coverage_at_{k}": round(float(len(all_recommended) / len(self.df)), 4),
        }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "vegetables_catalog.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compare text-only vs nutrition-only vs hybrid weights
    weight_configs = [1.0, 0.75, 0.5, 0.0]
    ablation_rows = []
    for w in weight_configs:
        rec = VegetableContentRecommender(df, text_weight=w)
        ev = rec.evaluate_recommendations(k=5)
        ablation_rows.append({"text_weight": w, "nutrition_weight": round(1.0 - w, 2), **ev})
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "hybrid_weight_ablation.csv", index=False)

    recommender = VegetableContentRecommender(df, text_weight=0.75)
    eval_metrics = recommender.evaluate_recommendations(k=5)

    sample_seeds = ["Spinach", "Broccoli", "Sweet Potato", "Eggplant", "Bell Pepper"]
    sample_recs = {}
    for veg in sample_seeds:
        recs = recommender.recommend_by_vegetable(veg, top_n=5)
        sample_recs[veg] = recs[["name", "category", "similarity_score"]].to_dict(orient="records")

    query_recs = recommender.recommend_by_query("crispy roasting high fiber autumn sweet", top_n=5)
    query_recs.to_csv(out_dir / "sample_query_recommendations.csv", index=False)

    # Plot 1: Similarity Heatmap for 16 Representative Vegetables
    rep_names = [
        "Spinach", "Kale", "Mustard Greens", "Broccoli", "Cauliflower", "Cabbage",
        "Carrot", "Beetroot", "Sweet Potato", "Potato", "Tomato", "Bell Pepper",
        "Eggplant", "Okra", "Cucumber", "Bottle Gourd",
    ]
    rep_idx = [df.index[df["name"] == n][0] for n in rep_names]
    sub_sim = recommender.hybrid_sim[np.ix_(rep_idx, rep_idx)]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(sub_sim, xticklabels=rep_names, yticklabels=rep_names, annot=True, fmt=".2f", cmap="YlGn", ax=ax, annot_kws={"size": 7.5})
    ax.set_title("Hybrid Content-Based Cosine Similarity Matrix (16 Representative Vegetables)")
    fig.tight_layout()
    fig.savefig(out_dir / "vegetable_similarity_heatmap.png", dpi=150)
    plt.close(fig)

    # Plot 2: 2D PCA Nutritional Space & Weight Ablation
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(recommender.nutr_matrix)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    cat_df = df.assign(PC1=coords[:, 0], PC2=coords[:, 1])
    sns.scatterplot(data=cat_df, x="PC1", y="PC2", hue="category", s=65, alpha=0.85, ax=axes[0])
    for _, row in cat_df.iloc[::3].iterrows():
        axes[0].text(row["PC1"] + 0.05, row["PC2"] + 0.05, row["name"], fontsize=7.5)
    axes[0].set_title("Nutritional Space (2D PCA) by Vegetable Category")
    axes[0].legend(fontsize=7.5, loc="best")

    ab_melt = ablation_df.melt(
        id_vars=["text_weight"],
        value_vars=["category_hit_rate_at_5", "category_norm_precision_at_5", "catalog_coverage_at_5"],
    )
    sns.lineplot(data=ab_melt, x="text_weight", y="value", hue="variable", marker="o", linewidth=2, ax=axes[1])
    axes[1].set_title("Hybrid Weight Ablation (Text TF-IDF vs Nutrition Similarity)")
    axes[1].set_xlabel("TF-IDF Text Weight (1 - Nutrition Weight)")
    axes[1].set_ylabel("Score")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_nutrition_and_ablation.png", dpi=150)
    plt.close(fig)

    results = {
        "catalog_size": int(len(df)),
        "categories": df["category"].value_counts().to_dict(),
        "hybrid_metrics_k5": eval_metrics,
        "sample_recommendations": sample_recs,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Hybrid evaluation:")
    print(json.dumps(eval_metrics, indent=2))
    return results


if __name__ == "__main__":
    run_pipeline()
