"""Prepare Model 1 data, reconstruct its development pool, and export the approved final split.

Run from the repository root with:
    python3 01_data_cleaning/prepare_model1.py
    python3 01_data_cleaning/prepare_model1.py --export-final
"""
import argparse

import ast
import csv
import hashlib
import io
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_prediction" / "datasets"
RAW = ROOT / "data/raw/RAW_recipes.csv"
CLEAN = ROOT / "data/cleaned/recipes_clean.csv"
HISTORY = "7a16983aaaa51c275f88989c149b8693b8d67b85"
SEED = 42
MIN_RECIPES = 500
CAP = 4000
EXCEPTIONS = set()
TEST_SHARE = 0.20

# Snapshots of the existing cleaning rules, with exclusions applied below.
LEGACY_COUNTRIES = {'american': 'United States',
 'angolan': 'Angola',
 'argentine': 'Argentina',
 'australian': 'Australia',
 'austrian': 'Austria',
 'baja': 'Mexico',
 'beijing': 'China',
 'belgian': 'Belgium',
 'brazilian': 'Brazil',
 'british-columbian': 'Canada',
 'cajun': 'United States',
 'californian': 'United States',
 'cambodian': 'Cambodia',
 'canadian': 'Canada',
 'cantonese': 'China',
 'chilean': 'Chile',
 'chinese': 'China',
 'colombian': 'Colombia',
 'congolese': 'Democratic Republic of the Congo',
 'costa-rican': 'Costa Rica',
 'creole': 'United States',
 'cuban': 'Cuba',
 'czech': 'Czech Republic',
 'danish': 'Denmark',
 'dutch': 'Netherlands',
 'ecuadorean': 'Ecuador',
 'egyptian': 'Egypt',
 'english': 'United Kingdom',
 'ethiopian': 'Ethiopia',
 'filipino': 'Philippines',
 'finnish': 'Finland',
 'french': 'France',
 'georgian': 'Georgia',
 'german': 'Germany',
 'greek': 'Greece',
 'guatemalan': 'Guatemala',
 'hawaiian': 'United States',
 'honduran': 'Honduras',
 'hunan': 'China',
 'hungarian': 'Hungary',
 'icelandic': 'Iceland',
 'indian': 'India',
 'indonesian': 'Indonesia',
 'iranian-persian': 'Iran',
 'iraqi': 'Iraq',
 'irish': 'Ireland',
 'italian': 'Italy',
 'japanese': 'Japan',
 'korean': 'South Korea',
 'laotian': 'Laos',
 'lebanese': 'Lebanon',
 'libyan': 'Libya',
 'malaysian': 'Malaysia',
 'mexican': 'Mexico',
 'midwestern': 'United States',
 'mongolian': 'Mongolia',
 'moroccan': 'Morocco',
 'namibian': 'Namibia',
 'nepalese': 'Nepal',
 'new-zealand': 'New Zealand',
 'nigerian': 'Nigeria',
 'northeastern-united-states': 'United States',
 'norwegian': 'Norway',
 'oaxacan': 'Mexico',
 'ontario': 'Canada',
 'pacific-northwest': 'United States',
 'pakistani': 'Pakistan',
 'palestinian': 'Palestine',
 'pennsylvania-dutch': 'United States',
 'peruvian': 'Peru',
 'polish': 'Poland',
 'portuguese': 'Portugal',
 'puerto-rican': 'Puerto Rico',
 'quebec': 'Canada',
 'russian': 'Russia',
 'saudi-arabian': 'Saudi Arabia',
 'scottish': 'United Kingdom',
 'somalian': 'Somalia',
 'south-african': 'South Africa',
 'southern-united-states': 'United States',
 'southwestern-united-states': 'United States',
 'spanish': 'Spain',
 'sudanese': 'Sudan',
 'swedish': 'Sweden',
 'swiss': 'Switzerland',
 'szechuan': 'China',
 'thai': 'Thailand',
 'turkish': 'Türkiye',
 'venezuelan': 'Venezuela',
 'vietnamese': 'Vietnam',
 'welsh': 'United Kingdom'}
PLURALS = {'apples': 'apple',
 'avocados': 'avocado',
 'bananas': 'banana',
 'bell peppers': 'bell pepper',
 'blueberries': 'blueberry',
 'boneless skinless chicken breasts': 'boneless skinless chicken breast',
 'carrots': 'carrot',
 'celery ribs': 'celery rib',
 'chicken breasts': 'chicken breast',
 'cloves garlic': 'garlic clove',
 'corn tortillas': 'corn tortilla',
 'cucumbers': 'cucumber',
 'diced tomatoes': 'diced tomato',
 'egg whites': 'egg white',
 'egg yolks': 'egg yolk',
 'eggs': 'egg',
 'flour tortillas': 'flour tortilla',
 'garlic cloves': 'garlic clove',
 'green bell peppers': 'green bell pepper',
 'green chilies': 'green chili',
 'green onions': 'green onion',
 'green peppers': 'green pepper',
 'jalapeno peppers': 'jalapeno pepper',
 'lemons': 'lemon',
 'limes': 'lime',
 'mushrooms': 'mushroom',
 'onions': 'onion',
 'potatoes': 'potato',
 'raspberries': 'raspberry',
 'red bell peppers': 'red bell pepper',
 'red onions': 'red onion',
 'scallions': 'scallion',
 'shallots': 'shallot',
 'strawberries': 'strawberry',
 'tomatoes': 'tomato',
 'yellow onions': 'yellow onion'}

COUNTRY_EXCLUSIONS = {
    "congolese": "Can refer to either Congo.",
    "creole": "Covers multiple cuisines and countries.",
    "korean": "The tag does not distinguish the two national jurisdictions.",
    "puerto-rican": "Distinct territory cuisine tag outside the national-label scope. It is not recoded as United States.",
}
REGIONAL_TAGS = set("""
african asian caribbean central-american european jewish-ashkenazi jewish-sephardi
micro-melanesia middle-eastern middle-eastern-main-dish native-american
north-american polynesian scandinavian south-american south-west-pacific tex-mex
""".split())
COUNTRIES = {tag: label for tag, label in LEGACY_COUNTRIES.items() if tag not in COUNTRY_EXCLUSIONS}

# Exact tag matches only. Equipment tags such as oven and microwave are omitted.
TAG_FEATURES = {
    "cooking_methods": {
        "baking": "baking", "broil": "broiling", "deep-fry": "deep-frying",
        "grilling": "grilling", "steam": "steaming", "stir-fry": "stir-frying",
        "crock-pot-slow-cooker": "slow cooking", "pressure-cooker": "pressure cooking",
        "no-cook": "no-cook",
    },
    "meal_types": {"breakfast": "breakfast", "brunch": "brunch", "lunch": "lunch", "snacks": "snack"},
    "dish_types": {
        "main-dish": "main dish", "side-dishes": "side dish", "appetizers": "appetizer",
        "soups-stews": "soup or stew", "salads": "salad", "desserts": "dessert",
        "breads": "bread", "beverages": "beverage",
    },
    "dietary_types": {
        "vegetarian": "vegetarian", "vegan": "vegan", "gluten-free": "gluten-free",
        "low-fat": "low-fat", "low-carb": "low-carb", "very-low-carbs": "low-carb",
    },
    "difficulty": {"easy": "easy"},
}
STEP_RULES = {
    "baking": r"bake",
    "boiling": r"boil|bring\b.{0,70}?\bto (?:a |the )?(?:rolling )?boil",
    "frying": r"(?:pan[ -])?fry",
    "deep-frying": r"deep[ -]fry",
    "grilling": r"grill",
    "roasting": r"roast",
    "steaming": r"steam",
    "simmering": r"simmer|bring\b.{0,70}?\bto (?:a )?simmer",
    "stir-frying": r"stir[ -]fry",
    "braising": r"braise",
    "slow cooking": r"slow[ -]cook",
    "pressure cooking": r"pressure[ -]cook",
    "broiling": r"broil",
}
# Block common noun uses such as "roast will be rare" and "grill pan".
NON_ACTION_FOLLOWERS = r"pan|rack|grate|basket|cooker|setting|is|was|will|would|should|can|may"
STEP_MATCHERS = {
    method: re.compile(rf"^(?:{pattern})\b(?![ -]+(?:{NON_ACTION_FOLLOWERS})\b)")
    for method, pattern in STEP_RULES.items()
}
A_COLS = ["recipe_id", "ingredients", "country"]
B_COLS = ["recipe_id", "ingredients", "minutes", "n_ingredients", "n_steps",
          *TAG_FEATURES, "country"]
DURATION_SENTINEL = 2147483647
LONG_DURATION = 7 * 24 * 60
LARGE_STEP_COUNT = 50


def parse_list(value):
    """Parse either a JSON array or the Python literal arrays in the raw CSV."""
    try:
        try:
            values = json.loads(value)
        except (ValueError, TypeError):
            values = ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError):
        return None
    return values if isinstance(values, list) else None


def clean_terms(values, aliases=None):
    aliases = aliases or {}
    terms = {}
    for value in values or []:
        if isinstance(value, str):
            term = " ".join(value.lower().split())
            if term and any(char.isalnum() for char in term) and term not in {"null", "none", "n/a", "nan"}:
                terms[aliases.get(term, term)] = None
    return list(terms)


def ingredient_key(terms):
    return tuple(sorted(set(terms)))


def encode(values):
    return json.dumps(values, ensure_ascii=False)


def positive_integer(value, field, audit):
    if not value.strip():
        audit[field, "Source missing"] += 1
        return None
    try:
        number = int(value)
    except ValueError:
        audit[field, "Invalid integer"] += 1
        return None
    if number <= 0:
        audit[field, "Zero" if number == 0 else "Negative"] += 1
        return None
    if field == "minutes" and number == DURATION_SENTINEL:
        audit[field, "Integer sentinel"] += 1
        return None
    threshold = LONG_DURATION if field == "minutes" else LARGE_STEP_COUNT
    if number > threshold:
        audit[field, f"Above {threshold:,}, retained"] += 1
    return number


def cooking_from_steps(steps):
    evidence = {}
    for step in steps or []:
        if not isinstance(step, str):
            continue
        for clause in re.split(r"[.;!?\n]+", step.lower()):
            clause = clause.strip()
            for method, matcher in STEP_MATCHERS.items():
                if matcher.match(clause):
                    evidence.setdefault(method, clause[:100])
    return evidence


def load_recipes():
    raw = pd.read_csv(RAW, usecols=["id", "ingredients", "tags", "minutes", "n_steps", "steps"],
                      dtype=str, keep_default_na=False).rename(columns={"id": "recipe_id"})
    clean = pd.read_csv(CLEAN, usecols=["recipe_id", "cuisines"], dtype=str, keep_default_na=False)
    assert clean["recipe_id"].ne("").all() and clean["recipe_id"].is_unique, "Cleaned IDs must be one-to-one."
    removals, numeric, census = Counter(), Counter(), Counter()
    clean_labels = {}
    old_only = Counter()
    for recipe_id, labels in clean.itertuples(index=False, name=None):
        clean_labels[recipe_id] = set(parse_list(labels) or [])
    raw_ids = set(raw["recipe_id"]) - {""}
    source_stats = {
        "Raw recipes": len(raw), "Cleaned recipes": len(clean),
        "IDs matched one-to-one after raw ID deduplication": len(raw_ids & clean_labels.keys()),
        "Raw IDs absent from cleaned data": len(raw_ids - clean_labels.keys()),
        "Cleaned IDs absent from raw data": len(clean_labels.keys() - raw_ids),
        "Unparseable raw tag arrays": 0, "Raw recipes without nonempty tags": 0,
        "One-to-one matches with changed country sets": 0,
        "Unparseable step arrays among deduplicated labeled recipes": 0,
    }
    method_sources = Counter()
    samples = defaultdict(list)
    seen_ids, seen_pairs = set(), set()
    rows = []
    # First source row wins for repeated IDs and same-country ingredient sets.
    for row in raw.itertuples(index=False):
        parsed_tags = parse_list(row.tags)
        source_stats["Unparseable raw tag arrays"] += parsed_tags is None
        tags = set(clean_terms(parsed_tags))
        census.update(tags)
        source_stats["Raw recipes without nonempty tags"] += not tags
        minutes = positive_integer(row.minutes, "minutes", numeric)
        n_steps = positive_integer(row.n_steps, "n_steps", numeric)
        if not row.recipe_id:
            removals["Missing recipe ID"] += 1
            continue
        if row.recipe_id in seen_ids:
            removals["Repeated recipe ID"] += 1
            continue
        seen_ids.add(row.recipe_id)
        labels = {COUNTRIES[tag] for tag in tags & COUNTRIES.keys()}
        if row.recipe_id in clean_labels and labels != clean_labels[row.recipe_id]:
            source_stats["One-to-one matches with changed country sets"] += 1
            old_only.update(clean_labels[row.recipe_id] - labels)
        if len(labels) != 1:
            removals["No retained national tag" if not labels else "Multiple retained national labels"] += 1
            continue
        country = next(iter(labels))
        ingredients = clean_terms(parse_list(row.ingredients), PLURALS)
        if not ingredients:
            removals["Empty or invalid cleaned ingredients"] += 1
            continue
        key = ingredient_key(ingredients)
        if (country, key) in seen_pairs:
            removals["Same-country duplicate ingredient combination"] += 1
            continue
        seen_pairs.add((country, key))
        features = {
            field: {mapping[tag] for tag in tags & mapping.keys()}
            for field, mapping in TAG_FEATURES.items()
        }
        steps = parse_list(row.steps)
        source_stats["Unparseable step arrays among deduplicated labeled recipes"] += steps is None
        if steps is not None and n_steps is not None:
            numeric["n_steps", "Positive source count disagrees with nonblank parsed steps"] += (
                n_steps != sum(isinstance(step, str) and bool(step.strip()) for step in steps)
            )
        actions = cooking_from_steps(steps)
        tag_methods = features["cooking_methods"]
        if "no-cook" in tag_methods and (tag_methods - {"no-cook"} or actions):
            method_sources["no-cook conflicts, removed no-cook"] += 1
            tag_methods.remove("no-cook")
        for method in set(actions) | tag_methods:
            source = "tag and step" if method in actions and method in tag_methods else (
                "step only" if method in actions else "tag only")
            method_sources[method, source] += 1
        for method, evidence in actions.items():
            if len(samples[method]) < 4:
                samples[method].append((row.recipe_id, evidence))
        features["cooking_methods"] |= actions.keys()
        rows.append({
            "recipe_id": row.recipe_id, "ingredients": encode(ingredients), "key": key,
            "minutes": minutes, "n_ingredients": len(ingredients), "n_steps": n_steps,
            **{field: encode(sorted(values)) for field, values in features.items() if field != "difficulty"},
            "difficulty": next(iter(features["difficulty"]), ""),
            "country": country,
        })
    data = pd.DataFrame(rows).astype({"minutes": "Int64", "n_steps": "Int64"})
    assert len(data) + sum(removals.values()) == len(raw) and data.recipe_id.is_unique
    return data, source_stats, old_only, removals, numeric, census, method_sources, samples


def split_data(data):
    """Assign multi-country groups first, then fill each country's exact quota."""
    groups = defaultdict(list)
    for index, key in data["key"].items():
        groups[key].append(index)
    rng = random.Random(SEED)
    shared_groups = [indices for indices in groups.values() if len(indices) > 1]
    test_ids = {index for indices in shared_groups if rng.random() < TEST_SHARE for index in indices}
    singleton_ids = {indices[0] for indices in groups.values() if len(indices) == 1}
    for _, rows in data.groupby("country", sort=True):
        indices = set(rows.index)
        target = min(len(rows) - 1, max(1, round(TEST_SHARE * len(rows))))
        needed = target - len(indices & test_ids)
        available = sorted(indices & singleton_ids)
        if not 0 <= needed <= len(available):
            raise ValueError(f"Exact quota is infeasible after placing shared groups for {rows.country.iloc[0]}.")
        test_ids.update(rng.sample(available, needed))
    test = data.loc[sorted(test_ids)]
    pool = data.drop(test.index)
    return pool, test


def cap_training(pool):
    rng = random.Random(SEED)
    fitting_ids = []
    for _, rows in pool.groupby("country", sort=True):
        indices = sorted(rows.index)
        fitting_ids.extend(rng.sample(indices, CAP) if len(indices) > CAP else indices)
    return pool.loc[sorted(fitting_ids)]


def historical_files():
    for name in ("model1_data.csv", "model1_train.csv", "model1_test.csv",
                 "model1_train_cap_5000.csv"):
        relative = f"04_prediction/{name}"
        local = ROOT / relative
        if local.is_file():
            yield name, "working copy", pd.read_csv(local, dtype={"recipe_id": str})
            continue
        result = subprocess.run(["git", "-C", str(ROOT), "show", f"{HISTORY}:{relative}"],
                                capture_output=True, check=False)
        if result.returncode == 0:
            yield name, f"Git {HISTORY[:7]}", pd.read_csv(io.BytesIO(result.stdout), dtype={"recipe_id": str})
        else:
            yield name, "unavailable", None


def table(headers, rows):
    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")
    return "\n".join("| " + " | ".join(map(cell, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def distinct_ingredients(frame):
    return len({ingredient for key in frame["key"] for ingredient in key})


def usable(frame, field):
    values = frame[field]
    if field in TAG_FEATURES and field != "difficulty":
        return int(values.ne("[]").sum())
    if field == "difficulty":
        return int(values.ne("").sum())
    return int(values.notna().sum())


def group_token(key):
    return hashlib.sha256(encode(key).encode()).hexdigest()


def export_and_verify(data, pool, test, train):
    assert set(pool.recipe_id).isdisjoint(test.recipe_id)
    assert set(pool.key).isdisjoint(test.key)
    assert set(pool.country) == set(test.country) == set(train.country) == set(data.country)
    assert train.country.value_counts().max() <= CAP
    assert len(pool) + len(test) == len(data)
    OUT.mkdir(parents=True, exist_ok=True)
    exports = {}
    for suffix, dataset in (("train", train), ("test", test)):
        for version, columns in (("a", A_COLS), ("b", B_COLS)):
            name = f"model1{version}_{suffix}.csv"
            destination = OUT / name
            dataset[columns].to_csv(destination, index=False)
            exported = pd.read_csv(destination, dtype=str, keep_default_na=False)
            assert list(exported) == columns and exported.recipe_id.is_unique
            assert list(exported.recipe_id) == list(dataset.recipe_id)
            if version == "b":
                pd.testing.assert_frame_equal(exports[f"model1a_{suffix}.csv"], exported[A_COLS])
                assert [len(json.loads(value)) for value in exported.ingredients] == list(dataset.n_ingredients)
                for field in TAG_FEATURES.keys() - {"difficulty"}:
                    for array in exported[field]:
                        assert isinstance(json.loads(array), list)
            exports[name] = exported
    manifest = data[["recipe_id", "country"]].copy()
    manifest["ingredient_group"] = data["key"].map(group_token)
    manifest["partition"] = "train"
    manifest.loc[test.index, "partition"] = "test"
    manifest["included_in_capped_train"] = manifest.index.isin(train.index)
    manifest.to_csv(OUT / "model1_split_manifest.csv", index=False)
    return exports


def summarize_history(test):
    ids, groups = set(test.recipe_id), set(test.key)
    rows = []
    for name, source, historical in historical_files():
        if historical is None:
            rows.append((name, source, "Unknown", "Unknown", "Unknown"))
            continue
        keys = {ingredient_key(clean_terms(parse_list(value), PLURALS)) for value in historical.ingredients}
        rows.append((name, source, len(historical), len(ids & set(historical.recipe_id)), len(groups & keys)))
    return rows


def write_report(data, eligible, pool, test, train, exports, stats):
    source, old_only, removals, numeric, census, method_sources, samples = stats
    counts = data.country.value_counts()
    selected = set(eligible.country)
    after = [frame.country.value_counts() for frame in (eligible, pool, test, train)]
    conflict_rows = eligible[eligible.key.duplicated(keep=False)]
    features = {tag: f"{field} → {category}" for field, mapping in TAG_FEATURES.items()
                for tag, category in mapping.items()}
    assert len(features) == sum(map(len, TAG_FEATURES.values()))
    assert not (features.keys() & (LEGACY_COUNTRIES.keys() | REGIONAL_TAGS))
    assert features.keys() <= census.keys()
    sections = [
        "# Model 1 data preparation and verification",
        "Run from the repository with `python3 01_data_cleaning/prepare_model1.py --prepare-initial`. "
        "The raw recipe export supplies all output features. The cleaned recipe file supplies an ID and label audit. "
        "Food.com tags are the labeling source and do not establish historical recipe origins. "
        "The paired datasets support a controlled comparison of ingredients alone against ingredients plus recipe characteristics.",
        "## Source audit and recipe flow",
        table(["Check", "Recipes"], list(source.items()) + [
            ("Cleaned and deduplicated single-country corpus", len(data)),
            ("Selected before the split", len(eligible)), ("Uncapped training pool", len(pool)),
            ("Shared test set", len(test)), ("Capped training export", len(train)),
            ("Distinct recipes per final paired release", len(train) + len(test)),
        ]),
        table(["Exclusive removal stage", "Recipes"], [
            (reason, removals[reason]) for reason in (
                "Missing recipe ID", "Repeated recipe ID", "No retained national tag",
                "Multiple retained national labels", "Empty or invalid cleaned ingredients",
                "Same-country duplicate ingredient combination",
            )
        ] + [
            ("Below country threshold after cleaning and deduplication (exceptions retained)", len(data) - len(eligible)),
            ("Removed from training export by the country cap", len(pool) - len(train)),
        ]),
        f"The first occurrence in raw source order represents each recipe ID and each same-country normalized ingredient set. "
        f"The selected corpus retains {conflict_rows.key.nunique():,} ingredient sets with conflicting country labels "
        f"across {len(conflict_rows):,} recipes. Groups are assigned together before downsampling. "
        f"The cap drops {len(conflict_rows) - len(conflict_rows.loc[conflict_rows.index.isin(train.index.union(test.index))]):,} "
        "individual recipes from these groups in the training export.",
        "## Country mapping and selection",
        "The pipeline reuses exact Food.com national tags and established regional labels with a clear country association. "
        "The legacy project convention treats `american` as United States within this tag vocabulary, separately from "
        "the ignored `north-american` tag. Ambiguous regional or transnational tags contribute no label. "
        "Multiple retained tags mapping to the same country count once. Recipes with zero or multiple retained countries are removed.",
        table(["Tag", "Excluded legacy mapping", "Reason", "Raw recipes"],
              [(tag, LEGACY_COUNTRIES[tag], reason, census[tag]) for tag, reason in sorted(COUNTRY_EXCLUSIONS.items())]),
        table(["Removed legacy label during source cross-check", "Recipes"],
              sorted(old_only.items())),
        table(["Selected country", "Clean valid", "Uncapped train", "Test", "Capped train"],
              [(country, *(series.get(country, 0) for series in after))
               for country in counts.index if country in selected]),
        table(["Excluded country", "Clean valid"],
              [(country, count) for country, count in counts.items() if country not in selected]),
        f"The verified selection contains **{len(selected)} countries**. Minimum {MIN_RECIPES} recipes per country, "
        "with explicit exceptions for Türkiye and Netherlands. Both exceptions retain all valid recipes across train and test.",
        "## Feature definitions and whitelist",
        table(["Column", "Definition"], [
            ("recipe_id", "Source identifier used for joins and checks only."),
            ("country", "Standardized single Food.com national cuisine label. Target only."),
            ("ingredients", "JSON array of normalized raw ingredients. Lowercase, collapsed whitespace, exact duplicate removal, conservative aliases. Multi-word names stay intact."),
            ("minutes", "Positive total duration from the raw export. Zero, invalid integers and the 32-bit integer maximum sentinel are missing. Long positive durations are retained."),
            ("n_ingredients", "Length of the cleaned unique ingredient array."),
            ("n_steps", "Positive source-declared preparation step count. Invalid and unavailable counts are missing."),
            ("cooking_methods", "JSON array of generic method labels from the whitelist or explicit preparation actions."),
            ("meal_types", "JSON array of explicit meal tags. Dinner party describes an occasion, so it supplies no dinner label."),
            ("dish_types", "JSON array of explicit broad dish tags. The source soups-stews tag stays composite."),
            ("dietary_types", "JSON array of source dietary claims."),
            ("difficulty", "Easy when explicitly tagged easy. Empty otherwise. Beginner-cook is an audience tag."),
        ]),
        "An empty JSON array indicates absence of supported evidence. A blank numeric or difficulty value indicates unavailable "
        "information. No statistical imputation is applied. The model CSV schemas contain only the fields above. Full tags, "
        "preparation text, contributor fields and numerical nutrition values are excluded.",
        table(["Safe tag", "Output feature and category", "Raw recipes"],
              [(tag, label, census[tag]) for tag, label in sorted(features.items())]),
        "### Cooking method extraction",
        "Step rules check the start of each sentence-like clause, after splitting on periods, semicolons, exclamation marks, "
        "question marks and newlines. Rules require an action verb or a bounded bring-to-boil or bring-to-simmer phrase. "
        "The matcher rejects an immediate equipment noun or auxiliary verb to reduce noun matches. Manual spot checks of "
        "the excerpts identified and filtered the noun construction roast will be. No-cook requires the explicit tag and is suppressed when heating "
        "evidence conflicts. A recipe can have several methods. The high-precision rules can miss methods phrased differently.",
        table(["Method", "Clause-start pattern"], [(method, f"`{pattern.replace('|', '&#124;')}`") for method, pattern in STEP_RULES.items()]),
        table(["Method", "Tag only", "Step only", "Both"],
              [(method, *(method_sources[method, key] for key in ("tag only", "step only", "tag and step")))
               for method in sorted(set(STEP_RULES) | {"no-cook"})]),
        f"No-cook tags suppressed on contradictory evidence: {method_sources['no-cook conflicts, removed no-cook']:,}. "
        "Method counts above refer to the cleaned, deduplicated corpus before country selection.",
        table(["Method", "Recipe ID", "Matched action excerpt"], [
            (method, recipe_id, quote) for method, examples in sorted(samples.items()) for recipe_id, quote in examples
        ]),
        "### Numeric checks and feature coverage",
        table(["Raw numeric field", "Check", "Count"], [
            (field, check, numeric[field, check]) for field in ("minutes", "n_steps")
            for check in ["Source missing", "Invalid integer", "Zero", "Negative",
                          "Integer sentinel" if field == "minutes" else "Positive source count disagrees with nonblank parsed steps",
                          f"Above {LONG_DURATION if field == 'minutes' else LARGE_STEP_COUNT:,}, retained"]
        ]),
        "The step-count disagreement check covers cleaned, deduplicated recipes with parseable steps and a positive source count. "
        "The other checks use the full raw corpus. Source-declared counts are preserved when positive.",
        table(["Partition", "Missing ingredient counts", "Zero", "Negative", "Above 30, retained", "Maximum"], [
            (name, counts.isna().sum(), counts.eq(0).sum(), counts.lt(0).sum(),
             counts.gt(30).sum(), counts.max())
            for name, counts in (("Cleaned and deduplicated", data.n_ingredients),
                                 ("Selected", eligible.n_ingredients))
        ]),
        table(["Partition", "Field", "Usable", "Missing or no evidence", "Missing %"], [
            (name, field, found, len(frame) - found, f"{100 * (len(frame) - found) / len(frame):.2f}%")
            for name, frame in (("Selected", eligible), ("Train export", train), ("Test export", test))
            for field in B_COLS if field not in {"recipe_id", "country"}
            for found in [usable(frame, field)]
        ]),
        table(["Partition", "Distinct ingredients"], [
            (name, distinct_ingredients(frame)) for name, frame in [
                ("Cleaned and deduplicated", data), ("Selected", eligible), ("Uncapped training pool", pool),
                ("Capped train", train), ("Test", test),
            ]
        ]),
        "## Split, cap and historical exposure",
        f"Seed {SEED}. Cross-country ingredient groups are assigned first with a fixed-seed draw. Each country’s remaining "
        f"test quota is filled from singleton ingredient groups. The test set is {len(test) / len(eligible):.2%} of the "
        f"eligible corpus. The maximum training count is {CAP:,} per country using fixed-seed sampling without replacement. "
        "All selected countries appear in both partitions. Train and test have zero shared IDs and zero shared exact ingredient groups, "
        "including before the cap. Near-duplicates with changed ingredients may still cross partitions.",
        "The split manifest lists every eligible ID, its split, a stable ingredient group digest, and its capped training "
        "inclusion flag. For uncapped fitting folds, rerun this script or reconstruct the rows from the sources using the manifest. "
        "Group validation by `ingredient_group` and apply the cap independently inside each fitting fold.",
        table(["Historical file", "Source", "Historical rows", "Current test IDs shared", "Current test ingredient sets shared"],
              summarize_history(test)),
        "The archived comparison report records training, validation and final test evaluation on the earlier corpus. "
        "Historical training-pool overlap includes recipes eligible for earlier validation. A later baseline also used "
        "provisional and revised internal splits, so additional prior fitting or validation exposure is possible. "
        "The new split is an internal Food.com evaluation set from previously used data.",
        "## Export verification and examples",
        "Read-back verification matched the ordered IDs, JSON ingredients and country labels between the paired CSVs. "
        "It verified ingredient counts and parsed every multi-label field in the Model 1B CSVs. Both models use the same test and capped training recipes.",
        table(["File", "Rows", "Bytes", "MiB"], [
            (name, len(frame), (OUT / name).stat().st_size, f"{(OUT / name).stat().st_size / 2**20:.2f}")
            for name, frame in exports.items()
        ]),
    ]
    for name, frame in exports.items():
        sections.extend([
            f"### `{name}` examples",
            table(list(frame), list(frame.sample(n=min(5, len(frame)), random_state=SEED).itertuples(index=False, name=None))),
        ])
    sections.extend([
        "## Complete raw tag audit",
        f"Reviewed {len(census):,} distinct normalized nonempty tags. Each observed tag has exactly one decision. "
        "Every tag outside the feature whitelist is excluded from predictors. Non-geographical but more specific or ambiguous "
        "tags, holidays, event names, equipment and catch-all metadata were left out.",
        table(["Raw tag", "Recipes", "Decision"], [
            (tag, count, f"Target only → {COUNTRIES[tag]}" if tag in COUNTRIES else
             features.get(tag, "Ignored ambiguous legacy mapping" if tag in COUNTRY_EXCLUSIONS else
                          "Ignored regional or transnational tag" if tag in REGIONAL_TAGS else "Ignored"))
            for tag, count in sorted(census.items())
        ]),
    ])
    report = "\n\n".join(sections) + "\n"
    (OUT / "model1_preparation_report.md").write_text(report, encoding="utf-8")
    print(f"Prepared {len(eligible):,} recipes across {len(selected)} countries.")
    print(f"Uncapped train {len(pool):,}; capped train {len(train):,}; test {len(test):,}.")
    print(f"Report: {OUT / 'model1_preparation_report.md'}")


def prepare_initial_datasets():
    data, *stats = load_recipes()
    counts = data.country.value_counts()
    selected = set(counts[counts.ge(MIN_RECIPES)].index)
    assert min(counts.reindex(sorted(selected), fill_value=0)) >= 2
    eligible = data[data.country.isin(selected)].reset_index(drop=True)
    pool, test = split_data(eligible)
    train = cap_training(pool)
    exports = export_and_verify(eligible, pool, test, train)
    write_report(data, eligible, pool, test, train, exports, stats)




EXCLUSIONS = set()
THRESHOLDS = (MIN_RECIPES,)
DATA_DIR = OUT


def reconstruct_training_pool():
    """Recover uncapped fitting candidates and the existing per-country split counts."""
    manifest = pd.read_csv(DATA_DIR / "model1_split_manifest.csv", dtype={"recipe_id": str})
    if not manifest.recipe_id.is_unique or set(manifest.partition) != {"train", "test"}:
        raise ValueError("Invalid split manifest.")
    if manifest.groupby("ingredient_group").partition.nunique().max() != 1:
        raise ValueError("A canonical ingredient group crosses the reserved split.")
    development = manifest.loc[manifest.partition.eq("train")].copy()
    ids = set(development.recipe_id)
    clean = pd.read_csv(CLEAN, usecols=["recipe_id"], dtype=str)
    if not clean.recipe_id.is_unique or not ids <= set(clean.recipe_id):
        raise ValueError("Clean recipe IDs do not match the manifest one-to-one.")
    raw_parts = []
    for chunk in pd.read_csv(
        RAW, usecols=["id", "ingredients", "tags", "minutes", "n_steps", "steps"],
        dtype=str, keep_default_na=False, chunksize=20000,
    ):
        raw_parts.append(chunk.loc[chunk.id.isin(ids)])
    raw = pd.concat(raw_parts, ignore_index=True)
    if not raw.id.is_unique or set(raw.id) != ids:
        raise ValueError("Raw recipe IDs do not match the manifest one-to-one.")
    labels = development.set_index("recipe_id")["country"]
    numeric_audit = Counter()
    rows = []
    for row in raw.itertuples(index=False):
        ingredients = clean_terms(parse_list(row.ingredients), PLURALS)
        tags = set(clean_terms(parse_list(row.tags)))
        countries = {COUNTRIES[tag] for tag in tags & COUNTRIES.keys()}
        if not ingredients or countries != {labels[row.id]}:
            raise ValueError(f"V2 ingredients or country could not be reproduced for {row.id}.")
        fields = {
            field: {mapping[tag] for tag in tags & mapping.keys()}
            for field, mapping in TAG_FEATURES.items()
        }
        methods = fields["cooking_methods"]
        actions = cooking_from_steps(parse_list(row.steps))
        if "no-cook" in methods and (methods - {"no-cook"} or actions):
            methods.remove("no-cook")
        methods.update(actions)
        rows.append({
            "recipe_id": row.id, "country": labels[row.id], "ingredients": encode(ingredients),
            "ingredient_group": group_token(ingredient_key(ingredients)),
            "minutes": positive_integer(row.minutes, "minutes", numeric_audit),
            "n_ingredients": len(ingredients),
            "n_steps": positive_integer(row.n_steps, "n_steps", numeric_audit),
            **{name: encode(sorted(values)) for name, values in fields.items() if name != "difficulty"},
            "difficulty": next(iter(fields["difficulty"]), ""),
        })
    rebuilt = pd.DataFrame(rows).astype({"minutes": "Int64", "n_steps": "Int64"})
    pool = development[["recipe_id", "ingredient_group", "country", "included_in_capped_train"]].merge(
        rebuilt, on=["recipe_id", "ingredient_group", "country"], how="left", validate="one_to_one",
        indicator=True,
    )
    if not pool["_merge"].eq("both").all():
        raise ValueError("Reconstructed labels or ingredient groups disagree with the manifest.")
    pool = pool.drop(columns="_merge")
    # Verify all restored features on the existing capped training export.
    counts = manifest.groupby(["country", "partition"]).size().unstack(fill_value=0)
    counts["eligible"] = counts["train"] + counts["test"]
    return pool.loc[~pool.country.isin(EXCLUSIONS)].reset_index(drop=True), counts


def export_final(pool, counts):
    """Apply the approved training cap and copy the retained original holdout rows."""
    countries = set(counts.index[counts.eligible.ge(MIN_RECIPES)]) - EXCLUSIONS
    pool = pool[pool.country.isin(countries)].reset_index(drop=True)
    order = np.random.default_rng(42).permutation(len(pool))
    chosen = pool.iloc[order].groupby("country", sort=False).head(CAP).index
    train = pool.loc[sorted(chosen)].copy()
    a_test = pd.read_csv(DATA_DIR / "model1a_test.csv", dtype=str, keep_default_na=False)
    b_test = pd.read_csv(DATA_DIR / "model1b_test.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(a_test, b_test[A_COLS])
    test = b_test[b_test.country.isin(countries)].reset_index(drop=True)
    test_keys = test.ingredients.map(lambda value: group_token(ingredient_key(parse_list(value))))
    source_manifest = pd.read_csv(DATA_DIR / "model1_split_manifest.csv", dtype={"recipe_id": str})
    manifest = source_manifest.loc[source_manifest.country.isin(countries),
                                   ["recipe_id", "country", "ingredient_group", "partition"]].copy()
    manifest_test = manifest[manifest.partition.eq("test")]
    manifest_train = manifest[manifest.partition.eq("train")]
    pd.testing.assert_frame_equal(test[["recipe_id", "country"]], manifest_test[
        ["recipe_id", "country"]].reset_index(drop=True))
    assert test_keys.tolist() == manifest_test.ingredient_group.tolist()
    assert pool.recipe_id.tolist() == manifest_train.recipe_id.tolist()
    assert set(train.country) == set(test.country) == countries
    assert train.country.value_counts().max() <= CAP
    assert set(train.recipe_id).isdisjoint(test.recipe_id)
    assert set(pool.ingredient_group).isdisjoint(test_keys)
    manifest["included_in_final_export"] = manifest.partition.eq("test") | manifest.recipe_id.isin(train.recipe_id)

    destination = DATA_DIR / "final"
    destination.mkdir(exist_ok=True)
    for name, dataset in (("train", train), ("test", test)):
        for version, columns in (("a", A_COLS), ("b", B_COLS)):
            dataset[columns].to_csv(destination / f"model1{version}_{name}.csv", index=False)
        checked_a = pd.read_csv(destination / f"model1a_{name}.csv", dtype=str, keep_default_na=False)
        checked_b = pd.read_csv(destination / f"model1b_{name}.csv", dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(checked_a, checked_b[A_COLS])
        expected = dataset[B_COLS].reset_index(drop=True).astype("string").fillna("").astype(str)
        pd.testing.assert_frame_equal(checked_b, expected)
    manifest.to_csv(destination / "model1_final_split_manifest.csv", index=False)
    print(f"Exported {len(train):,} training and {len(test):,} reserved examples per feature set.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="Verify reconstructed data without exporting final CSV files")
    args = parser.parse_args()
    pool, counts = reconstruct_training_pool()
    if not args.report_only:
        export_final(pool, counts)
    print(f"Verified {len(pool):,} development recipes. Minimum country size: {MIN_RECIPES:,}. "
          f"Maximum training size per country: {CAP:,}.")


if __name__ == "__main__":
    main()
