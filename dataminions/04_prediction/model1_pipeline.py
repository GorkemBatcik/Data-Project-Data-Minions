"""Approved Model 1 features, fitted prediction pipeline and recipe input contract."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01_data_cleaning"))
from prepare_model1 import PLURALS, STEP_RULES, TAG_FEATURES, clean_terms

NUM = ["minutes", "n_ingredients", "n_steps"]
MULTI = ["cooking_methods", "meal_types", "dish_types", "dietary_types"]
A = ["recipe_id", "ingredients", "country"]
B = ["recipe_id", "ingredients", *NUM, *MULTI, "difficulty", "country"]
OPTIONS = {field: sorted(set(TAG_FEATURES[field].values())) for field in [*MULTI, "difficulty"]}
OPTIONS["cooking_methods"] = sorted(set(OPTIONS["cooking_methods"]) | set(STEP_RULES))
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def words(items):
    return [word for item in items for word in TOKEN.findall(item)]


def with_unknown(items):
    return items or ["(unknown)"]


def parse_recipes(frame):
    result = frame.copy()
    for col in ["ingredients", *MULTI]:
        result[col] = result[col].map(json.loads)
    for col in NUM:
        result[col] = pd.to_numeric(result[col].replace("", np.nan), errors="raise")
    return result


def make_recipe(ingredients, **optional):
    terms = clean_terms(ingredients, PLURALS)
    row = {"ingredients": terms, "n_ingredients": len(terms),
           "minutes": optional.get("minutes", np.nan), "n_steps": optional.get("n_steps", np.nan),
           **{col: optional.get(col, []) for col in MULTI}, "difficulty": optional.get("difficulty", "")}
    return pd.DataFrame([row])


class CuisinePipeline:
    """Own the trained sparse feature transforms, classifier and application temperature."""

    def __init__(self, view):
        if view not in {"1A", "1B"}:
            raise ValueError(f"Unknown feature set {view}")
        self.view = view
        self.temperature = 1.0

    def fit(self, recipes, country):
        self.ingredient_encoder = TfidfVectorizer(analyzer=words, binary=True, dtype=np.float64)
        self.ingredient_encoder.fit(recipes.ingredients)
        if self.view == "1B":
            self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            self.scaler = StandardScaler()
            self.scaler.fit(self.imputer.fit_transform(recipes[NUM]))
            self.multi_encoders = {
                col: CountVectorizer(analyzer=with_unknown, binary=True, dtype=np.float64).fit(recipes[col])
                for col in MULTI
            }
            self.difficulty_encoder = OneHotEncoder(handle_unknown="ignore").fit(self._difficulty(recipes))
        self.classifier = LogisticRegression(C=1, max_iter=500)
        self.classifier.fit(self.transform(recipes), country)
        self.classes_ = self.classifier.classes_
        return self

    @staticmethod
    def _difficulty(recipes):
        return recipes[["difficulty"]].replace("", "(unknown)")

    def transform(self, recipes):
        ingredient_matrix = self.ingredient_encoder.transform(recipes.ingredients)
        if self.view == "1A":
            return ingredient_matrix
        numeric = self.scaler.transform(self.imputer.transform(recipes[NUM]))
        blocks = [ingredient_matrix, sparse.csr_matrix(numeric),
                  sparse.csr_matrix(recipes[NUM].isna().to_numpy(dtype=float))]
        blocks.extend(self.multi_encoders[col].transform(recipes[col]) for col in MULTI)
        blocks.append(self.difficulty_encoder.transform(self._difficulty(recipes)))
        return sparse.hstack(blocks, format="csr")

    def scores(self, recipes):
        return self.classifier.decision_function(self.transform(recipes))

    def predict_proba(self, recipes, *, calibrated=True):
        return softmax(self.scores(recipes) / (self.temperature if calibrated else 1.0), axis=1)

    def predict(self, recipes):
        return self.classes_[self.predict_proba(recipes).argmax(axis=1)]

    def recognized_tokens(self, ingredients):
        return set(words(ingredients)) & self.ingredient_encoder.vocabulary_.keys()
