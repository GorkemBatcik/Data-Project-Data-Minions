"""Verify the approved release, calibrate from development only, and evaluate locked models."""

import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from model1_pipeline import A, B, MULTI, NUM, OPTIONS, CuisinePipeline, make_recipe, parse_recipes

SEED, THREADS = 42, 3
VIEWS = ("1A", "1B")
APPROVED = {"1A": [65.93, 90.01, 58.05], "1B": [66.12, 90.21, 58.97]}
METRICS = ("Accuracy", "Top-3 Accuracy", "Balanced Accuracy")


def group_digest(value):
    canonical = json.dumps(sorted(set(json.loads(value))), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_release(root):
    directory = root / "04_prediction/datasets/final"
    manifest = pd.read_csv(directory / "model1_final_split_manifest.csv", dtype={"recipe_id": str})
    assert manifest.recipe_id.is_unique
    assert set(manifest.partition) == {"train", "test"}
    assert manifest.groupby("ingredient_group").partition.nunique().max() == 1
    assert len(manifest) == 59484 and manifest.country.nunique() == 15
    frames = {}
    for part, size in (("train", 30380), ("test", 11898)):
        left, right = [pd.read_csv(directory / f"model1{view}_{part}.csv", dtype=str, keep_default_na=False)
                       for view in ("a", "b")]
        assert list(left) == A and list(right) == B
        pd.testing.assert_frame_equal(left, right[A])
        expected = manifest[manifest.partition.eq(part) & manifest.included_in_final_export].reset_index(drop=True)
        assert len(expected) == len(right) == size and right.recipe_id.is_unique
        assert right.country.nunique() == 15 and set(right.country) == set(manifest.country)
        pd.testing.assert_frame_equal(right[["recipe_id", "country"]], expected[["recipe_id", "country"]])
        assert right.ingredients.map(group_digest).tolist() == expected.ingredient_group.tolist()
        frame = parse_recipes(right)
        assert frame.ingredients.map(len).eq(frame.n_ingredients).all()
        assert all(frame[col].map(lambda x: isinstance(x, list) and set(x) <= set(OPTIONS[col])).all()
                   for col in MULTI)
        frame["ingredient_group"] = expected.ingredient_group
        frames[part] = frame
    train, holdout = frames["train"], frames["test"]
    assert train.country.value_counts().max() == 5000
    assert not set(train.recipe_id) & set(holdout.recipe_id)
    assert not set(train.ingredient_group) & set(holdout.ingredient_group)
    return train, holdout


def folds(frame, count, seed):
    splits = list(StratifiedGroupKFold(count, shuffle=True, random_state=seed).split(
        frame, frame.country, frame.ingredient_group))
    for fit, valid in splits:
        assert set(frame.iloc[fit].country) == set(frame.iloc[valid].country) == set(frame.country)
        assert not set(frame.iloc[fit].ingredient_group) & set(frame.iloc[valid].ingredient_group)
    return splits


def fit_view(view, frame):
    with threadpool_limits(limits=THREADS):
        return CuisinePipeline(view).fit(frame, frame.country)


def labels_as_indices(labels, classes):
    return np.searchsorted(classes, labels.to_numpy())


def fit_temperature(logits, y):
    """Fit one positive temperature using multiclass negative log likelihood."""
    result = minimize_scalar(
        lambda log_t: log_loss(y, softmax(logits / np.exp(log_t), axis=1), labels=np.arange(logits.shape[1])),
        bounds=(-2.3, 2.3), method="bounded",
    )
    if not result.success:
        raise RuntimeError("Temperature fitting did not converge.")
    return float(np.exp(result.x))


def ranking(logits):
    return np.argsort(-logits, axis=1, kind="stable")[:, :3]


def calibration_curve(probabilities, y):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y
    bins = np.minimum((10 * confidence).astype(int), 9)
    rows = []
    for i in range(10):
        mask = bins == i
        if mask.any():
            rows.append({"bin": i, "count": int(mask.sum()), "confidence": float(confidence[mask].mean()),
                         "observed": float(correct[mask].mean())})
    ece = sum(row["count"] * abs(row["confidence"] - row["observed"]) for row in rows) / len(y)
    return rows, float(ece)


def calibrate_on_training(train):
    """Compare raw and temperature probabilities using leakage-safe nested folds."""
    classes = np.array(sorted(train.country.unique()))
    outer = folds(train, 5, SEED)
    inner = [folds(train.iloc[fit].reset_index(drop=True), 3, SEED + i + 1)
             for i, (fit, _) in enumerate(outer)]
    diagnostics = {}
    for view in VIEWS:
        raw_logits = np.empty((len(train), len(classes)))
        calibrated = np.empty_like(raw_logits)
        nested_temperatures = []
        for i, (fit, valid) in enumerate(outer):
            subset = train.iloc[fit].reset_index(drop=True)
            inner_logits = np.empty((len(subset), len(classes)))
            for inner_fit, inner_valid in inner[i]:
                model = fit_view(view, subset.iloc[inner_fit])
                assert np.array_equal(model.classes_, classes)
                inner_logits[inner_valid] = model.scores(subset.iloc[inner_valid])
            temperature = fit_temperature(inner_logits, labels_as_indices(subset.country, classes))
            model = fit_view(view, subset)
            assert np.array_equal(model.classes_, classes)
            raw_logits[valid] = model.scores(train.iloc[valid])
            calibrated[valid] = softmax(raw_logits[valid] / temperature, axis=1)
            nested_temperatures.append(temperature)
            print(f"{view} calibration fold {i + 1}/5", flush=True)
        y = labels_as_indices(train.country, classes)
        raw = softmax(raw_logits, axis=1)
        raw_loss = log_loss(y, raw, labels=np.arange(len(classes)))
        candidate_loss = log_loss(y, calibrated, labels=np.arange(len(classes)))
        raw_curve, raw_ece = calibration_curve(raw, y)
        calibrated_curve, calibrated_ece = calibration_curve(calibrated, y)
        raw_ranks, calibrated_ranks = ranking(raw), ranking(calibrated)
        assert np.array_equal(raw_ranks, calibrated_ranks)
        # Predeclared rule: prefer the candidate only if it improves nested OOF log loss.
        final_temperature = fit_temperature(raw_logits, y) if candidate_loss < raw_loss else 1.0
        diagnostics[view] = {
            "raw_log_loss": raw_loss, "candidate_log_loss": candidate_loss, "raw_ece": raw_ece,
            "candidate_ece": calibrated_ece, "raw_curve": raw_curve, "candidate_curve": calibrated_curve,
            "nested_temperatures": nested_temperatures, "application_temperature": final_temperature,
            "method": "temperature scaling" if candidate_loss < raw_loss else "original probabilities",
            "top3_rank_changes": int(np.any(raw_ranks != calibrated_ranks, axis=1).sum()),
        }
    return diagnostics


def refit_locked(train, diagnostics):
    models, seconds = {}, {}
    for view in VIEWS:
        start = perf_counter()
        models[view] = fit_view(view, train)
        seconds[view] = perf_counter() - start
        models[view].temperature = diagnostics[view]["application_temperature"]
    return models, seconds


def score_holdout(models, training_seconds, holdout):
    """Score the matched original classifier rankings once, after locking both models."""
    results = {}
    for view, model in models.items():
        y = labels_as_indices(holdout.country, model.classes_)
        with threadpool_limits(limits=THREADS):
            start = perf_counter()
            logits = model.scores(holdout)
            raw = softmax(logits, axis=1)
            elapsed = perf_counter() - start
        top = ranking(raw)
        assert np.array_equal(top, ranking(softmax(logits / model.temperature, axis=1)))
        correct = top[:, 0] == y
        top3 = np.any(top == y[:, None], axis=1)
        matrix = confusion_matrix(y, top[:, 0], labels=np.arange(len(model.classes_)))
        countries = {}
        for i, country in enumerate(model.classes_):
            mask = y == i
            countries[country] = {"support": int(mask.sum()), "correct": int(correct[mask].sum()),
                                  "top3_correct": int(top3[mask].sum()), "recall": float(correct[mask].mean()),
                                  "top3_accuracy": float(top3[mask].mean())}
        results[view] = {
            "accuracy": float(correct.mean()), "top3_accuracy": float(top3.mean()),
            "balanced_accuracy": float(np.diag(matrix).dot(1 / matrix.sum(axis=1)) / len(model.classes_)),
            "correct": int(correct.sum()), "top3_correct": int(top3.sum()), "countries": countries,
            "confusion": matrix.tolist(), "train_seconds": training_seconds[view], "prediction_seconds": elapsed,
        }
    return results


def save_and_verify(root, models, diagnostics, results):
    destination = root / "04_prediction/models"
    destination.mkdir(exist_ok=True)
    metadata = {
        "classes": models["1A"].classes_.tolist(), "training_size": 30380, "holdout_size": 11898,
        "configuration": {"algorithm": "LogisticRegression", "C": 1, "class_weight": None,
                          "max_iter": 500, "encoding": "word-level TF-IDF with binary term counts",
                          "eligibility": 500, "training_cap": 5000, "seed": SEED},
        "required_input": ["ingredients"], "model_1B_fields": [*NUM, *MULTI, "difficulty"],
        "vocab_options": OPTIONS, "versions": {"python": platform.python_version(),
            "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "joblib": joblib.__version__},
        "preprocessing": "V2 ingredient normalization, Unicode word vocabulary, training-only IDF. Model 1B also "
                         "uses median imputation, standardized numeric values with missingness flags, and unknown "
                         "categories for empty multi-label fields and difficulty. Ingredient count is derived.",
        "calibration": diagnostics, "holdout": results, "development_pct": APPROVED,
        "holdout_scope": "Internal holdout with historical project exposure",
    }
    probe = make_recipe(["tomatoes", "olive oil", "basil", "garlic", "mozzarella"])
    for view, model in models.items():
        path = destination / f"model{view.lower()}.joblib"
        joblib.dump(model, path, compress=3)
        reread = joblib.load(path)
        assert np.array_equal(model.predict(probe), reread.predict(probe))
        for calibrated in (False, True):
            np.testing.assert_array_equal(model.predict_proba(probe, calibrated=calibrated),
                                          reread.predict_proba(probe, calibrated=calibrated))
    (destination / "model1_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    return metadata
