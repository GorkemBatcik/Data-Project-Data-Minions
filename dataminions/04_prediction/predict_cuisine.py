"""Interactive terminal predictor for the two saved Dataminions Model 1 pipelines."""

import re
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from model1_pipeline import OPTIONS, make_recipe, words

MODEL_DIR = Path(__file__).resolve().parent / "models"
LABELS = {
    "cooking_methods": "Cooking methods", "meal_types": "Meal types", "dish_types": "Dish types",
    "dietary_types": "Dietary characteristics", "difficulty": "Difficulty",
}


def read_positive_integer(label):
    while True:
        response = input(f"{label} (Enter to skip): ").strip()
        if not response:
            return np.nan
        if re.fullmatch(r"[0-9]{1,10}", response) and 0 < int(response) < 2147483647:
            return int(response)
        print("Enter a positive whole number smaller than 2,147,483,647, or press Enter to skip.")


def read_categories(field):
    choices = OPTIONS[field]
    multiple = field != "difficulty"
    suffix = "comma-separated, Enter to skip" if multiple else "Enter to skip"
    print(f"{LABELS[field]} options: {', '.join(choices)}")
    while True:
        raw = input(f"{LABELS[field]} ({suffix}): ")
        values = list(dict.fromkeys(" ".join(term.lower().split()) for term in raw.split(",") if term.strip()))
        unknown = [term for term in values if term not in choices]
        if unknown:
            print(f"Unsupported option(s): {', '.join(unknown)}. Try again or press Enter to skip.")
        elif not multiple and len(values) > 1:
            print("Choose one difficulty or press Enter to skip.")
        else:
            return values if multiple else (values[0] if values else "")


def load_models(model_dir=MODEL_DIR):
    return {view: joblib.load(model_dir / f"model{view.lower()}.joblib") for view in ("1A", "1B")}


def format_probability(probability):
    if probability >= 0.9995:
        return ">99.9%"
    if probability < 0.0005:
        return "<0.1%"
    return f"{probability:.1%}"


def show_predictions(models, recipe):
    terms = recipe.ingredients.iloc[0]
    entered = set(words(terms))
    recognized = set.union(*(model.recognized_tokens(terms) for model in models.values()))
    if not recognized:
        print("No ingredient words are recognized. Estimates are withheld. Try adding familiar ingredients.")
        return
    if len(recognized) <= 1 or len(recognized) / len(entered) < 0.5:
        print(f"Limited ingredient information: {len(recognized)} of {len(entered)} ingredient words recognized.")
        print("Treat these estimates with extra caution.")
    elif entered - recognized:
        print(f"Recognition: {len(recognized)} of {len(entered)} ingredient words. Unrecognized words were ignored.")
    descriptions = {"1A": "Ingredients only", "1B": "Ingredients and recipe characteristics"}
    for view, model in models.items():
        with threadpool_limits(limits=3):
            probabilities = model.predict_proba(recipe)[0]
        order = np.argsort(-probabilities, kind="stable")[:3]
        print(f"\nModel {view} — {descriptions[view]}")
        for rank, index in enumerate(order, 1):
            print(f"{rank}. {model.classes_[index]}: {format_probability(probabilities[index])}")
    print("\nThese estimates rank 15 supported cuisines. A recipe's true cultural origin can differ from the predicted label.")


def main():
    try:
        models = load_models()
    except (OSError, ImportError, ValueError) as error:
        print(f"Could not load the saved pipelines: {error}")
        print("Use the package versions in models/model1_metadata.json and check that both model files exist.")
        return 1
    print("DATAMINIONS — CUISINE PREDICTOR")
    try:
        while True:
            ingredients = input("\nEnter ingredients separated by commas (or type exit): ").strip()
            if ingredients.casefold() == "exit":
                break
            recipe = make_recipe(ingredients.split(","))
            terms = recipe.ingredients.iloc[0]
            if not terms:
                print("Enter at least one ingredient.")
                continue
            if not any(model.recognized_tokens(terms) for model in models.values()):
                show_predictions(models, recipe)
                continue
            minutes = read_positive_integer("Total preparation and cooking time in minutes")
            n_steps = read_positive_integer("Number of preparation steps")
            categories = {field: read_categories(field) for field in LABELS}
            recipe = make_recipe(ingredients.split(","), minutes=minutes, n_steps=n_steps, **categories)
            show_predictions(models, recipe)
    except (EOFError, KeyboardInterrupt):
        print()
    print("Goodbye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
