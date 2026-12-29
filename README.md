# Vegetable Recommender — Content-Based Filtering

> **Data Science Masterclass — Project 15**

Hybrid **Content-Based Filtering** vegetable recommendation engine combining **TF-IDF vectorization** over culinary metadata (`category`, `season`, `taste_profile`, `texture`, `cooking_methods`, `cuisine_tags`, `description`) with **StandardScaler-normalized nutritional cosine similarity** (`calories_kcal`, `protein_g`, `fiber_g`, `vitamin_c_mg`, `iron_mg`, `potassium_mg`), both aligned to `[0, 1]`.

## Dataset Overview
- **File:** `data/vegetables_catalog.csv` (60 vegetables across 15 culinary categories, 16 attributes)
- **Supported Recommendation Modes:**
  - `recommend_by_vegetable(name, top_n=5, max_calories=None, season=None)`
  - `recommend_by_query(query_text, top_n=5)` (free-text culinary preference search)

## Verified Evaluation (`k = 5`, `text_weight = 0.75`, `nutrition_weight = 0.25`)

- **Category Hit-Rate@5:** `0.9636` (96.36%)
- **Normalized Category Precision@5:** `0.8209` (82.09%)
- **Culinary Tag Jaccard@5:** `0.1964`
- **Intra-List Diversity@5:** `0.7239`
- **Catalog Coverage@5:** `0.9833` (98.33%)

### Sample Recommendations
- **Similar to `Spinach`:** `Swiss Chard` (`0.4945`), `Mustard Greens` (`0.4036`), `Kale` (`0.3844`), `Arugula` (`0.3800`), `Fenugreek Leaves` (`0.3764`)
- **Similar to `Sweet Potato`:** `Yam` (`0.4424`), `Potato` (`0.4225`), `Taro` (`0.4196`), `Parsnip` (`0.3322`), `Ginger` (`0.2549`)
- **Similar to `Bell Pepper`:** `Green Chili` (`0.4157`), `Tomato` (`0.3986`), `Eggplant` (`0.3196`), `Okra` (`0.3162`), `Bitter Gourd` (`0.3161`)

## Visualizations

![Vegetable Hybrid Cosine Similarity Heatmap](outputs/vegetable_similarity_heatmap.png)
![PCA Nutritional Map and Weight Ablation](outputs/pca_nutrition_and_ablation.png)

## Project Structure

```text
├── data/vegetables_catalog.csv
├── notebooks/vegetable_recommender_content_based.ipynb
├── outputs/
│   ├── metrics.json
│   ├── hybrid_weight_ablation.csv
│   ├── sample_query_recommendations.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
https://github.com/Chandrimapaul123
