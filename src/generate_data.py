"""Curated culinary and nutritional vegetable catalog generator for Content-Based Filtering."""

from pathlib import Path
import pandas as pd


# (name, category, season, color, taste_profile, texture, cooking_methods, cuisine_tags, kcal, protein_g, fiber_g, vit_c_mg, iron_mg, potassium_mg, description)
VEGETABLE_RECORDS = [
    ("Spinach", "Leafy Green", "Winter", "Dark Green", "earthy mild mineral", "tender leafy", "saute steam blend curry soup", "Indian Mediterranean Continental", 23, 2.9, 2.2, 28.1, 2.7, 558, "Iron-rich leafy green ideal for curries, salads, smoothies, and sautes"),
    ("Kale", "Leafy Green", "Winter", "Dark Green", "earthy slightly-bitter peppery", "crisp fibrous", "roast saute massage salad bake", "Mediterranean American Continental", 49, 4.3, 3.6, 120.0, 1.5, 491, "Nutrient-dense cruciferous green great for crispy chips, salads, and stews"),
    ("Swiss Chard", "Leafy Green", "Spring", "Multicolor", "earthy mildly-sweet mineral", "tender crisp-stem", "saute braise stir-fry soup", "Mediterranean European", 19, 1.8, 1.6, 30.0, 1.8, 379, "Vibrant stemmed leafy green suitable for garlic sautes and tarts"),
    ("Arugula", "Leafy Green", "Spring", "Green", "peppery tangy nutty", "delicate leafy", "raw salad pizza-topping pesto", "Italian Mediterranean", 25, 2.6, 1.6, 15.0, 1.5, 369, "Peppery salad green pairing with citrus, tomatoes, and grilled dishes"),
    ("Romaine Lettuce", "Leafy Green", "Spring", "Light Green", "mild crisp fresh", "crunchy watery", "raw salad grill wrap", "American Mediterranean", 17, 1.2, 2.1, 4.0, 1.0, 247, "Crisp lettuce staples for Caesar salads, wraps, and quick grilling"),
    ("Bok Choy", "Leafy Green", "Spring", "Green White", "mild sweet crisp", "juicy crunchy-stem", "stir-fry steam braise soup", "Chinese Asian", 13, 1.5, 1.0, 45.0, 0.8, 252, "Crunchy Asian cabbage used widely in stir-fries and noodle broths"),
    ("Mustard Greens", "Leafy Green", "Winter", "Dark Green", "peppery pungent spicy", "tender coarse", "braise saute curry pickle", "Indian Southern-US Asian", 27, 2.9, 3.2, 70.0, 1.6, 384, "Bold peppery greens used in sarson saag, stir-fries, and southern braises"),
    ("Fenugreek Leaves", "Leafy Green", "Winter", "Green", "bitter aromatic herbal", "delicate leafy", "saute curry paratha knead", "Indian Middle-Eastern", 49, 4.4, 4.8, 52.0, 1.9, 340, "Aromatic bitter-sweet leaves known as methi in Indian flatbreads and curries"),
    ("Collard Greens", "Leafy Green", "Winter", "Dark Green", "earthy mild smoky-friendly", "sturdy thick", "braise simmer steam wrap", "Southern-US African", 32, 3.0, 4.0, 35.3, 0.5, 213, "Hearty brassica leaves prized for slow braising and healthy wraps"),
    ("Watercress", "Leafy Green", "Spring", "Green", "peppery zesty fresh", "delicate crisp", "raw salad soup sandwich", "European British Asian", 11, 2.3, 0.5, 43.0, 0.2, 330, "Aquatic peppery green rich in vitamin C for soups and salads"),
    ("Cabbage", "Cruciferous", "Winter", "Pale Green", "mild sweet slightly-peppery", "crunchy layered", "stir-fry ferment steam raw slaw", "Indian Asian European", 25, 1.3, 2.5, 36.6, 0.5, 170, "Versatile crunchy brassica for slaws, kimchi, curries, and stir-fries"),
    ("Broccoli", "Cruciferous", "Winter", "Green", "earthy mildly-bitter nutty", "firm floret", "steam roast stir-fry soup", "Asian Continental American", 34, 2.8, 2.6, 89.2, 0.7, 316, "Fiber-rich cruciferous florets great for roasting, steaming, and stir-fries"),
    ("Cauliflower", "Cruciferous", "Winter", "White", "mild nutty subtly-sweet", "dense crumbly", "roast curry mash steam grill", "Indian Mediterranean Continental", 25, 1.9, 2.0, 48.2, 0.4, 299, "Mild brassica head used in gobi curries, roasted steaks, and low-carb rice"),
    ("Brussels Sprouts", "Cruciferous", "Autumn", "Green", "nutty earthy sweet-when-roasted", "dense layered", "roast pan-sear shave bake", "European American", 43, 3.4, 3.8, 85.0, 1.4, 389, "Mini cabbages that caramelize beautifully when roasted or charred"),
    ("Kohlrabi", "Cruciferous", "Winter", "Pale Green", "sweet mild peppery", "crisp juicy", "raw slaw roast stir-fry curry", "Indian German European", 27, 1.7, 3.6, 62.0, 0.4, 350, "Crunchy turnip-like stem brassica used in salads, curries, and roasting"),
    ("Carrot", "Root", "Winter", "Orange", "sweet earthy aromatic", "crunchy firm", "roast raw soup stew stir-fry", "Global Indian Continental Asian", 41, 0.9, 2.8, 5.9, 0.3, 320, "Sweet orange root vegetable rich in beta-carotene for soups, salads, and desserts"),
    ("Beetroot", "Root", "Winter", "Deep Red", "earthy sweet mineral", "dense firm", "roast boil pickle juice salad", "European Indian Mediterranean", 43, 1.6, 2.8, 4.9, 0.8, 325, "Earthy ruby root rich in nitrates for roasting, salads, and borscht"),
    ("Radish", "Root", "Spring", "Red White", "peppery crisp zesty", "crunchy watery", "raw pickle paratha salad roast", "Indian Asian European", 16, 0.7, 1.6, 14.8, 0.3, 233, "Sharp crunchy root for salads, pickled toppings, and stuffed flatbreads"),
    ("Daikon", "Root", "Winter", "White", "mildly-peppery crisp clean", "juicy crunchy", "pickle simmer raw soup stir-fry", "Japanese Korean Indian", 18, 0.6, 1.6, 22.0, 0.4, 227, "Mild giant white radish used in Asian broths, pickles, and curries"),
    ("Turnip", "Root", "Autumn", "Purple White", "earthy mildly-peppery sweet", "firm dense", "roast mash stew braise pickle", "European Middle-Eastern Indian", 28, 0.9, 1.8, 21.0, 0.3, 191, "Classic root vegetable suited for stews, roasting, and pickling"),
    ("Parsnip", "Root", "Winter", "Cream", "sweet nutty spiced", "starchy firm", "roast mash soup puree", "British European American", 75, 1.2, 4.9, 17.0, 0.6, 375, "Sweet winter root with high fiber ideal for roasting and creamy purees"),
    ("Celeriac", "Root", "Autumn", "Beige", "earthy celery-like nutty", "knobby dense", "mash roast soup remoulade", "French European", 42, 1.5, 1.8, 8.0, 0.7, 300, "Aromatic celery root used in velvety purees, soups, and French salads"),
    ("Sweet Potato", "Tuber", "Autumn", "Orange", "sweet creamy earthy", "starchy smooth", "bake roast mash fry curry", "American Asian Indian", 86, 1.6, 3.0, 2.4, 0.6, 337, "Naturally sweet energy-dense tuber for baking, roasting, and spiced fries"),
    ("Potato", "Tuber", "All-Season", "Tan", "neutral starchy comforting", "fluffy waxy", "boil roast fry mash bake curry", "Global Indian European American", 77, 2.0, 2.2, 19.7, 0.8, 421, "Staple starchy tuber adaptable to roasting, mashing, frying, and curries"),
    ("Yam", "Tuber", "Autumn", "Brown", "mild earthy starchy", "dense dry", "boil roast curry fry mash", "African Caribbean Indian", 118, 1.5, 4.1, 17.1, 0.5, 816, "Hearty potassium-rich tuber great for slow-simmered curries and roasting"),
    ("Taro", "Tuber", "Monsoon", "Brown Cream", "nutty subtly-sweet starchy", "creamy dense", "boil fry steam curry bake", "Indian Asian Pacific", 112, 1.5, 4.1, 4.5, 0.6, 591, "Velvety tropical corm used in crispy fries, curries, and steamed dishes"),
    ("Onion", "Allium", "All-Season", "Red White", "pungent savory sweet-when-caramelized", "crisp layered", "saute caramelize raw roast grill", "Global Indian Mediterranean Asian", 40, 1.1, 1.7, 7.4, 0.2, 146, "Foundational aromatic bulb for sauces, curries, salads, and caramelization"),
    ("Garlic", "Allium", "All-Season", "White", "pungent aromatic spicy savory", "firm clove", "saute roast mince infuse raw", "Global Mediterranean Asian Indian", 149, 6.4, 2.1, 31.2, 1.7, 401, "Intensely aromatic allium bulb foundational across nearly every cuisine"),
    ("Leek", "Allium", "Winter", "Green White", "mild sweet onion-like", "tender silky", "braise soup saute roast", "French European British", 61, 1.5, 1.8, 12.0, 2.1, 180, "Delicate sweet allium stalk famous for potato leek soup and braises"),
    ("Shallot", "Allium", "All-Season", "Purplish", "sweet delicate garlicky-onion", "crisp fine", "saute fry dressing roast", "French Southeast-Asian Indian", 72, 2.5, 3.2, 8.0, 1.2, 334, "Refined aromatic allium ideal for vinaigrettes, sambars, and crispy garnishes"),
    ("Tomato", "Fruit Vegetable", "Summer", "Red", "umami tangy sweet", "juicy soft", "raw sauce roast grill stew", "Mediterranean Indian Mexican Global", 18, 0.9, 1.2, 13.7, 0.3, 237, "Juicy umami-rich fruit vegetable essential for sauces, salads, and curries"),
    ("Bell Pepper", "Fruit Vegetable", "Summer", "Red Yellow", "sweet crisp fruity", "crunchy thick-walled", "roast stir-fry stuff raw grill", "Mediterranean Mexican Asian", 31, 1.0, 2.1, 127.7, 0.4, 211, "Vitamin-C powerhouse sweet pepper ideal for stuffing, roasting, and stir-fries"),
    ("Eggplant", "Fruit Vegetable", "Summer", "Purple", "mild smoky-friendly slightly-bitter", "spongy creamy", "roast grill fry curry bake", "Indian Mediterranean Asian", 25, 1.0, 3.0, 2.2, 0.2, 229, "Absorbent glossy nightshade ideal for smoky bharta, moussaka, and grilling"),
    ("Okra", "Fruit Vegetable", "Summer", "Green", "mild grassy earthy", "tender mucilaginous", "fry saute roast stew curry", "Indian Southern-US Middle-Eastern", 33, 1.9, 3.2, 23.0, 0.6, 299, "Pod vegetable loved in crispy spiced fries, bhindi masala, and gumbos"),
    ("Zucchini", "Squash", "Summer", "Green", "mild delicate fresh", "tender watery", "grill saute spiralize bake roast", "Mediterranean Italian American", 17, 1.2, 1.0, 17.9, 0.4, 261, "Low-calorie summer squash great for grilling, noodles, and ratatouille"),
    ("Cucumber", "Gourd", "Summer", "Green", "cool mild watery refreshing", "crunchy crisp", "raw salad pickle raita juice", "Global Indian Mediterranean Asian", 15, 0.7, 0.5, 2.8, 0.3, 147, "Hydrating crunchy gourd served raw in salads, raitas, and pickles"),
    ("Bitter Gourd", "Gourd", "Summer", "Green", "bitter pungent sharp", "firm bumpy", "fry stuff saute curry", "Indian Asian", 17, 1.0, 2.8, 84.0, 0.4, 296, "Traditional medicinal bitter gourd used in stuffed karela and stir-fries"),
    ("Bottle Gourd", "Gourd", "Summer", "Pale Green", "mild watery sweet", "soft spongy", "simmer curry soup stew", "Indian Asian", 14, 0.6, 0.5, 10.1, 0.2, 150, "Light hydrating lauki gourd ideal for digestible curries and soups"),
    ("Ridge Gourd", "Gourd", "Monsoon", "Green", "mild subtly-sweet earthy", "soft fibrous", "saute curry chutney", "Indian Asian", 20, 1.2, 1.1, 12.0, 0.4, 139, "Ridged green gourd suited for quick spiced sautes and lentil stews"),
    ("Snake Gourd", "Gourd", "Monsoon", "Light Green", "mild fresh grassy", "tender soft", "stir-fry stuff curry", "Indian Southeast-Asian", 18, 0.8, 0.9, 10.0, 0.3, 145, "Slender hydrating gourd cooked with lentils, coconut, or spices"),
    ("Pumpkin", "Squash", "Autumn", "Orange", "sweet nutty earthy", "creamy dense", "roast soup curry bake puree", "American Indian Global", 26, 1.0, 0.5, 9.0, 0.8, 340, "Sweet autumn squash versatile for velvety soups, pies, and curries"),
    ("Butternut Squash", "Squash", "Autumn", "Tan Orange", "sweet nutty buttery", "velvety dense", "roast soup puree risotto", "American European", 45, 1.0, 2.0, 21.0, 0.7, 352, "Sweet caramelizing winter squash ideal for roasted cubes and bisques"),
    ("Acorn Squash", "Squash", "Autumn", "Dark Green", "mildly-sweet nutty", "fibrous tender", "roast bake stuff", "American", 40, 0.8, 1.5, 11.0, 0.7, 347, "Ribbed autumn squash built for stuffing and maple-herb roasting"),
    ("Green Peas", "Legume Pod", "Winter", "Green", "sweet fresh starchy", "popping tender", "steam boil saute curry soup", "Indian British Continental Asian", 81, 5.4, 5.7, 40.0, 1.5, 244, "Protein- and fiber-rich sweet green peas popular in curries and pilafs"),
    ("French Beans", "Legume Pod", "All-Season", "Green", "crisp mild fresh", "snappy tender", "stir-fry steam saute roast", "Global French Indian Asian", 31, 1.8, 2.7, 12.2, 1.0, 211, "Snappy slender green beans great for blanched sides and stir-fries"),
    ("Snow Peas", "Legume Pod", "Spring", "Bright Green", "sweet crisp fresh", "flat crunchy", "stir-fry raw steam", "Chinese Asian", 42, 2.8, 2.6, 60.0, 2.1, 200, "Edible flat pea pods prized for crisp stir-fries and salads"),
    ("Edamame", "Legume Pod", "Summer", "Green", "nutty buttery mild", "firm chewy", "steam boil roast salad", "Japanese Asian", 121, 11.9, 5.2, 6.1, 2.3, 436, "High-protein immature soybeans enjoyed steamed with sea salt or in bowls"),
    ("Sweet Corn", "Grain Vegetable", "Summer", "Yellow", "sweet juicy milky", "popping crisp", "boil grill roast saute soup", "American Mexican Indian", 86, 3.3, 2.0, 6.8, 0.5, 270, "Sweet golden kernels popular grilled on the cob, in chowders, and salads"),
    ("Asparagus", "Stem", "Spring", "Green", "grassy nutty savory", "tender crisp-tip", "roast grill steam pan-sear", "European American", 20, 2.2, 2.1, 5.6, 2.1, 202, "Delicate spring spears ideal for high-heat roasting and grilling"),
    ("Celery", "Stem", "All-Season", "Pale Green", "herbaceous salty fresh", "stringy crunchy", "raw soup stock stir-fry braise", "European American Asian", 14, 0.7, 1.6, 3.1, 0.2, 260, "Aromatic crunchy stalks essential for mirepoix, stocks, and snacks"),
    ("Fennel", "Stem", "Winter", "Pale Green", "anise sweet crisp", "crunchy layered", "roast shave salad braise", "Italian Mediterranean", 31, 1.2, 3.1, 12.0, 0.7, 414, "Licorice-scented crisp bulb delicious shaved raw or caramelized in the oven"),
    ("Bamboo Shoots", "Stem", "Spring", "Cream", "mild earthy neutral", "crisp crunchy", "stir-fry simmer curry pickle", "Chinese Thai Japanese", 27, 2.6, 2.2, 4.0, 0.5, 533, "Crunchy Asian shoots that absorb savory sauces in curries and woks"),
    ("Lotus Root", "Stem", "Autumn", "Cream", "mildly-sweet nutty", "crunchy porous", "fry stir-fry braise pickle", "Indian Chinese Japanese", 74, 2.6, 4.9, 44.0, 1.2, 556, "Lacy crunchy aquatic stem loved in spicy stir-fries and lotus chips"),
    ("Button Mushroom", "Fungi", "All-Season", "White", "umami earthy savory", "meaty tender", "saute roast grill soup pizza", "Global European Indian Asian", 22, 3.1, 1.0, 2.1, 0.5, 318, "Savory umami-rich fungi suitable for sautes, curries, omelets, and soups"),
    ("Artichoke", "Flower Bud", "Spring", "Green", "nutty earthy slightly-sweet", "tender meaty-heart", "steam braise roast grill", "Mediterranean Italian", 47, 3.3, 5.4, 11.7, 1.3, 370, "High-fiber Mediterranean flower bud prized for steamed leaves and hearts"),
    ("Drumstick Moringa", "Pod", "Summer", "Green", "earthy savory slightly-bitter", "fibrous juicy", "simmer curry sambar stew", "South-Indian", 37, 2.1, 3.2, 141.0, 0.4, 461, "Vitamin-C rich moringa pods foundational to South Indian sambar and curries"),
    ("Ginger", "Rhizome", "All-Season", "Tan", "spicy zesty aromatic", "fibrous juicy", "grate infuse stir-fry tea curry", "Asian Indian Global", 80, 1.8, 2.0, 5.0, 0.6, 415, "Warming pungent rhizome essential for stir-fries, curries, and teas"),
    ("Endive", "Leafy Green", "Winter", "Pale Yellow", "bitter crisp nutty", "crunchy boat-leaf", "raw salad grill braise", "French European", 17, 1.3, 3.1, 6.5, 0.8, 314, "Crisp mildly bitter chicory leaves suited for chicory salads and appetizers"),
    ("Green Chili", "Fruit Vegetable", "All-Season", "Green", "hot spicy pungent", "crisp thin", "saute pickle temper raw", "Indian Mexican Thai", 40, 2.0, 1.5, 242.5, 1.2, 340, "Fiery capsicum pepper rich in vitamin C used for tempering and salsas"),
    ("Bunching Scallion", "Allium", "All-Season", "Green White", "mild fresh onion-like", "crisp hollow", "raw garnish stir-fry grill", "Asian Mexican Global", 32, 1.8, 2.6, 18.8, 1.5, 276, "Fresh green onion shoots used as crisp aromatics and garnishes"),
]


def generate_vegetables_catalog() -> pd.DataFrame:
    cols = [
        "name", "category", "season", "color", "taste_profile", "texture",
        "cooking_methods", "cuisine_tags", "calories_kcal", "protein_g",
        "fiber_g", "vitamin_c_mg", "iron_mg", "potassium_mg", "description",
    ]
    df = pd.DataFrame(VEGETABLE_RECORDS, columns=cols)
    df.insert(0, "vegetable_id", [f"VEG-{i+1:03d}" for i in range(len(df))])
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "vegetables_catalog.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_vegetables_catalog()
    df.to_csv(out_path, index=False)
    print(f"Saved vegetables catalog {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
