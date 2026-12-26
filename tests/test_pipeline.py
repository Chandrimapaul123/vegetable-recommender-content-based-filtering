from pathlib import Path
import pandas as pd
from src.train import VegetableContentRecommender, run_pipeline


def test_vegetable_recommender():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["catalog_size"] >= 55
    assert results["hybrid_metrics_k5"]["category_hit_rate_at_5"] >= 0.85
    assert results["hybrid_metrics_k5"]["category_norm_precision_at_5"] >= 0.65
    assert results["hybrid_metrics_k5"]["catalog_coverage_at_5"] >= 0.80

    df = pd.read_csv(project_root / "data" / "vegetables_catalog.csv")
    rec = VegetableContentRecommender(df)
    spinach_recs = rec.recommend_by_vegetable("Spinach", top_n=5)
    assert len(spinach_recs) == 5
    assert "Spinach" not in spinach_recs["name"].tolist()

    query_recs = rec.recommend_by_query("sweet orange roasting autumn", top_n=3)
    assert len(query_recs) == 3

    for fname in [
        "metrics.json",
        "hybrid_weight_ablation.csv",
        "sample_query_recommendations.csv",
        "vegetable_similarity_heatmap.png",
        "pca_nutrition_and_ablation.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
