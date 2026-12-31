"""
Project-defined taxonomy for the Food-101 dataset.

Food-101 supplies dish labels only. Cuisine and flavour labels below are
curated heuristics for this student project; they are not official Food-101
annotations and should be reviewed by the project team.

Flavour is SINGLE-LABEL here to match the current src/train.py implementation,
which uses CrossEntropyLoss for both cuisine and flavour.
"""

# Keep these names in a stable order: model output indices depend on this order.
CUISINES = [
    "American",
    "Indian",
    "Italian",
    "Japanese",
    "Mediterranean",
    "Mexican",
    "Middle Eastern",
    "Other",
]

FLAVOURS = ["Sweet", "Savory", "Spicy", "Sour", "Umami"]

# Canonical Food-101 class names (lowercase, underscore-separated).
DISH_LABELS = [
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake",
    "ceviche", "cheesecake", "cheese_plate", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", " churros".strip(),
    "clam_chowder", "club_sandwich", "crab_cakes", "creme_b rulee".replace(" ", ""),
    "croque_madame", "cup_cakes", "deviled_eggs", "donuts", "dumplings",
    "edamame", "eggs_benedict", "escargots", "falafel", "filet_mignon",
    "fish_and_chips", "foie_gras", "french_fries", "french_onion_soup",
    "french_toast", "fried_calamari", "fried_rice", "frozen_yogurt", "garlic_bread",
    "gnocchi", "greek_salad", "grilled_cheese_sandwich", "grilled_salmon",
    "guacamole", "gyoza", "hamburger", "hot_and_sour_soup", "hot_dog",
    "huevos_rancheros", "hummus", "ice_cream", "lasagna", "lobster_bisque",
    "lobster_roll_sandwich", "macaroni_and_cheese", " macarons".strip(),
    "miso_soup", "mussels", " nachos".strip(), "omelette", "onion_rings",
    "oysters", "pad_thai", "paella", "pancakes", " panna_cotta".strip(),
    "peking_duck", "pho", "pizza", " pork_chop".strip(), "poutine",
    "prime_rib", "pulled_pork_sandwich", " ramen".strip(), " ravioli".strip(),
    " red_velvet_cake".strip(), " risotto".strip(), "samosa", "sashimi",
    "scallops", "seaweed_salad", "shrimp_and_grits", "spaghetti_bolognese",
    "spaghetti_carbonara", "spring_rolls", "steak", "strawberry_shortcake",
    "sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare", "waffles",
]

# One primary cuisine per dish. "Other" is used where a dish is not clearly
# represented by the seven chosen cuisine groups.
_CUISINE_GROUPS = {
    "American": [
        "apple_pie", "baby_back_ribs", "breakfast_burrito", "chicken_wings",
        "clam_chowder", "club_sandwich", "crab_cakes", "eggs_benedict",
        "filet_mignon", "fish_and_chips", "french_fries", "grilled_cheese_sandwich",
        "hamburger", "hot_dog", "lobster_roll_sandwich", "macaroni_and_cheese",
        "onion_rings", "pancakes", "poutine", "prime_rib", "pulled_pork_sandwich",
        "shrimp_and_grits", "steak",
    ],
    "Indian": ["chicken_curry", "samosa"],
    "Italian": [
        "cannoli", "gnocchi", "lasagna", "pizza", "ravioli", "risotto",
        "spaghetti_bolognese", "spaghetti_carbonara", "tiramisu",
    ],
    "Japanese": [
        "edamame", "miso_soup", "peking_duck", "ramen", "sashimi", "seaweed_salad",
        "sushi", "takoyaki",
    ],
    "Mediterranean": [
        "beef_carpaccio", "beet_salad", "bruschetta", "caesar_salad", "caprese_salad",
        "cheese_plate", "escargots", "falafel", "foie_gras", "greek_salad",
        "grilled_salmon", "hummus", "mussels", "oysters", "scallops", "tuna_tartare",
    ],
    "Mexican": [
        "chicken_quesadilla", "guacamole", "huevos_rancheros", "nachos", "tacos",
    ],
    "Middle Eastern": ["baklava", "hummus", "falafel"],
}

# Explicit primary flavour tags. These are human-curated labels, not measured
# from pixels; texture alone cannot reliably determine taste.
_FLAVOUR_GROUPS = {
    "Sweet": [
        "apple_pie", "baklava", "beignets", "bread_pudding", "cannoli",
        "carrot_cake", "cheesecake", "chocolate_cake", "chocolate_mousse",
        "churros", "creme_brulee", "cup_cakes", "donuts", "french_toast",
        "frozen_yogurt", "ice_cream", "macarons", "pancakes", "panna_cotta",
        "red_velvet_cake", "strawberry_shortcake", "tiramisu", "waffles",
    ],
    "Spicy": [
        "chicken_curry", "chicken_wings", "huevos_rancheros", "nachos",
        "pad_thai", "samosa", "tacos",
    ],
    "Sour": ["ceviche", "hot_and_sour_soup", "greek_salad", "guacamole"],
    "Umami": [
        "beef_carpaccio", "beef_tartare", "bibimbap", "dumplings", "fried_rice",
        "gyoza", "miso_soup", "mussels", "oysters", "ramen", "sashimi",
        "seaweed_salad", "sushi", "takoyaki", "tuna_tartare",
    ],
    "Savory": [],  # Default for all remaining dishes.
}

DISH_TO_CUISINE = {}
for _cuisine, _dishes in _CUISINE_GROUPS.items():
    for _dish in _dishes:
        if _dish in DISH_TO_CUISINE:
            # Keep the first declared cuisine in case of overlapping cuisines.
            continue
        DISH_TO_CUISINE[_dish] = _cuisine

DISH_TO_FLAVOUR = {}
for _flavour, _dishes in _FLAVOUR_GROUPS.items():
    for _dish in _dishes:
        DISH_TO_FLAVOUR.setdefault(_dish, _flavour)

for _dish in DISH_LABELS:
    DISH_TO_CUISINE.setdefault(_dish, "Other")
    DISH_TO_FLAVOUR.setdefault(_dish, "Savory")

CUISINE_TO_IDX = {name: idx for idx, name in enumerate(CUISINES)}
FLAVOUR_TO_IDX = {name: idx for idx, name in enumerate(FLAVOURS)}

# Compatibility aliases used by different parts of the project.
CUISINE_LABELS = CUISINES
FLAVOUR_LABELS = FLAVOURS

def get_attributes(dish_name: str):
    """Return (cuisine_name, flavour_name) for a Food-101 class name."""
    dish_name = dish_name.lower().replace(" ", "_")
    if dish_name not in DISH_TO_CUISINE:
        raise KeyError(f"Unknown Food-101 dish: {dish_name}")
    return DISH_TO_CUISINE[dish_name], DISH_TO_FLAVOUR[dish_name]

def validate_taxonomy():
    """Raise an error if a Food-101 class is missing or a label is invalid."""
    missing_cuisine = set(DISH_LABELS) - set(DISH_TO_CUISINE)
    missing_flavour = set(DISH_LABELS) - set(DISH_TO_FLAVOUR)
    invalid_cuisine = set(DISH_TO_CUISINE.values()) - set(CUISINES)
    invalid_flavour = set(DISH_TO_FLAVOUR.values()) - set(FLAVOURS)
    if missing_cuisine or missing_flavour or invalid_cuisine or invalid_flavour:
        raise ValueError(
            f"Invalid taxonomy: missing cuisine={missing_cuisine}, "
            f"missing flavour={missing_flavour}, invalid cuisine={invalid_cuisine}, "
            f"invalid flavour={invalid_flavour}"
        )
    return True

validate_taxonomy()
