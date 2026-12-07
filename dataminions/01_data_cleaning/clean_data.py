import ast
import json
import os
import re
import pandas as pd


def parse_list(val):
  try:
    return ast.literal_eval(val)
  except Exception:
    return []


def clean_ingredients(raw_str):
  items = parse_list(raw_str)
  cleaned = [re.sub(r'\s+', ' ', i.strip().lower()) for i in items if i.strip()]
  return json.dumps(cleaned)


def clean_tags(raw_str):
  items = parse_list(raw_str)
  cleaned = [i.strip().lower() for i in items if i.strip()]
  return json.dumps(cleaned)


def extract_cuisines(raw_str, cuisine_map):
  tags = parse_list(raw_str)
  matched = set()
  for t in tags:
    clean_t = t.strip().lower()
    if clean_t in cuisine_map:
      matched.add(cuisine_map[clean_t])
  return json.dumps(sorted(list(matched)))


def main():
  raw_dir = os.path.join('data', 'raw')
  clean_dir = os.path.join('data', 'cleaned')
  os.makedirs(clean_dir, exist_ok=True)

  recipes_in = os.path.join(raw_dir, 'RAW_recipes.csv')
  interactions_in = os.path.join(raw_dir, 'RAW_interactions.csv')
  recipes_out = os.path.join(clean_dir, 'recipes_clean.csv')
  interactions_out = os.path.join(clean_dir, 'interactions_clean.csv')

  print('=' * 65)
  print('DATAMINIONS: COMPREHENSIVE DATA CLEANING & CLASSIFICATION')
  print('=' * 65)

  print('\n[1/4] Loading raw datasets...')
  recipes = pd.read_csv(recipes_in)
  interactions = pd.read_csv(interactions_in)
  print(f'-> RAW_recipes     : {recipes.shape[0]:,} rows, {recipes.shape[1]} cols')
  print(
      f'-> RAW_interactions: {interactions.shape[0]:,} rows,'
      f' {interactions.shape[1]} cols'
  )

  print('\n[2/4] Cleaning and classifying recipes...')
  name_missing = recipes['name'].isna().sum()
  recipes['name'] = recipes['name'].fillna('')

  rec_dupes = recipes.duplicated().sum()
  recipes = recipes.drop_duplicates(subset=['id'])

  # Comprehensive mapping of national, regional, and subnational tags to standardized countries
  cuisine_map = {
      # Europe
      'italian': 'Italy',
      'french': 'France',
      'greek': 'Greece',
      'spanish': 'Spain',
      'portuguese': 'Portugal',
      'german': 'Germany',
      'austrian': 'Austria',
      'swiss': 'Switzerland',
      'belgian': 'Belgium',
      'dutch': 'Netherlands',
      'english': 'United Kingdom',
      'scottish': 'United Kingdom',
      'welsh': 'United Kingdom',
      'irish': 'Ireland',
      'danish': 'Denmark',
      'swedish': 'Sweden',
      'norwegian': 'Norway',
      'finnish': 'Finland',
      'icelandic': 'Iceland',
      'polish': 'Poland',
      'czech': 'Czech Republic',
      'hungarian': 'Hungary',
      'russian': 'Russia',
      'georgian': 'Georgia',
      # Asia & Middle East
      'turkish': 'Türkiye',
      'chinese': 'China',
      'cantonese': 'China',
      'szechuan': 'China',
      'hunan': 'China',
      'beijing': 'China',
      'japanese': 'Japan',
      'korean': 'South Korea',
      'mongolian': 'Mongolia',
      'thai': 'Thailand',
      'vietnamese': 'Vietnam',
      'filipino': 'Philippines',
      'indonesian': 'Indonesia',
      'malaysian': 'Malaysia',
      'cambodian': 'Cambodia',
      'laotian': 'Laos',
      'indian': 'India',
      'pakistani': 'Pakistan',
      'nepalese': 'Nepal',
      'iranian-persian': 'Iran',
      'iraqi': 'Iraq',
      'saudi-arabian': 'Saudi Arabia',
      'lebanese': 'Lebanon',
      'palestinian': 'Palestine',
      # Africa
      'moroccan': 'Morocco',
      'egyptian': 'Egypt',
      'libyan': 'Libya',
      'sudanese': 'Sudan',
      'ethiopian': 'Ethiopia',
      'somalian': 'Somalia',
      'nigerian': 'Nigeria',
      'angolan': 'Angola',
      'congolese': 'Democratic Republic of the Congo',
      'namibian': 'Namibia',
      'south-african': 'South Africa',
      # Americas
      'american': 'United States',
      'southern-united-states': 'United States',
      'southwestern-united-states': 'United States',
      'northeastern-united-states': 'United States',
      'midwestern': 'United States',
      'pacific-northwest': 'United States',
      'californian': 'United States',
      'hawaiian': 'United States',
      'cajun': 'United States',
      'creole': 'United States',
      'pennsylvania-dutch': 'United States',
      'canadian': 'Canada',
      'british-columbian': 'Canada',
      'ontario': 'Canada',
      'quebec': 'Canada',
      'mexican': 'Mexico',
      'baja': 'Mexico',
      'oaxacan': 'Mexico',
      'cuban': 'Cuba',
      'puerto-rican': 'Puerto Rico',
      'costa-rican': 'Costa Rica',
      'guatemalan': 'Guatemala',
      'honduran': 'Honduras',
      'brazilian': 'Brazil',
      'argentine': 'Argentina',
      'peruvian': 'Peru',
      'chilean': 'Chile',
      'colombian': 'Colombia',
      'venezuelan': 'Venezuela',
      'ecuadorean': 'Ecuador',
      # Oceania
      'australian': 'Australia',
      'new-zealand': 'New Zealand',
  }

  print('   - Standardizing ingredient names...')
  clean_ing_col = recipes['ingredients'].apply(clean_ingredients)

  print('   - Standardizing tags...')
  clean_tag_col = recipes['tags'].apply(clean_tags)

  print('   - Extracting standardized national cuisines...')
  cuisines_col = recipes['tags'].apply(
      lambda t: extract_cuisines(t, cuisine_map)
  )

  # Retain only the 7 essential columns
  recipes_clean = pd.DataFrame({
      'recipe_id': recipes['id'],
      'name': recipes['name'],
      'contributor_id': recipes['contributor_id'],
      'ingredients': clean_ing_col,
      'n_ingredients': recipes['n_ingredients'],
      'tags': clean_tag_col,
      'cuisines': cuisines_col,
  })

  print('\n[3/4] Cleaning interactions...')
  int_dupes = interactions.duplicated().sum()
  interactions = interactions.drop_duplicates()

  valid_recipe_ids = set(recipes_clean['recipe_id'])
  interactions_clean = interactions[
      interactions['recipe_id'].isin(valid_recipe_ids)
  ]
  orphans = len(interactions) - len(interactions_clean)

  # Retain only the 4 essential columns (user_id, recipe_id, date, rating)
  interactions_clean = interactions_clean[
      ['user_id', 'recipe_id', 'date', 'rating']
  ]

  print('\n[4/4] Exporting cleaned datasets...')
  recipes_clean.to_csv(recipes_out, index=False)
  interactions_clean.to_csv(interactions_out, index=False)
  print(f'-> Saved: {recipes_out}')
  print(f'-> Saved: {interactions_out}')

  # ---------------------------------------------------------
  # Summary & Diagnostic Report
  # ---------------------------------------------------------
  print('\n' + '=' * 65)
  print('DATA INTEGRITY & CLASSIFICATION SUMMARY REPORT')
  print('=' * 65)

  print('\n--- RECIPES DATASET ---')
  print(f'Final Row Count        : {len(recipes_clean):,}')
  print(
      f'Missing Names Imputed  : {name_missing} ->'
      f' {recipes_clean["name"].isna().sum()}'
  )
  print(f'Duplicate Rows Dropped : {rec_dupes}')

  # Ingredient metrics
  all_ingredients = set()
  for ing_list in recipes_clean['ingredients'].apply(json.loads):
    all_ingredients.update(ing_list)
  print(f'Unique Ingredients     : {len(all_ingredients):,}')

  # Cuisine classification breakdown
  cuisine_series = recipes_clean['cuisines'].apply(json.loads)
  cuisine_lengths = cuisine_series.apply(len)
  cuisine_counts = cuisine_series.explode().value_counts().dropna()

  total_recipes = len(recipes_clean)
  classified_count = (cuisine_lengths > 0).sum()
  single_count = (cuisine_lengths == 1).sum()
  multi_count = (cuisine_lengths > 1).sum()
  unclassified_count = (cuisine_lengths == 0).sum()

  print('\n--- CUISINE CLASSIFICATION METRICS ---')
  print(f'Total Countries Identified: {len(cuisine_counts)}')
  print(
      f'Classified Recipes        : {classified_count:,}'
      f' ({classified_count/total_recipes*100:.2f}%)'
  )
  print(
      f'Single-Cuisine Recipes    : {single_count:,}'
      f' ({single_count/total_recipes*100:.2f}%)'
  )
  print(
      f'Multi-Cuisine Recipes     : {multi_count:,}'
      f' ({multi_count/total_recipes*100:.2f}%)'
  )
  print(
      f'Unclassified Recipes      : {unclassified_count:,}'
      f' ({unclassified_count/total_recipes*100:.2f}%)'
  )

  print('\nTop 20 Countries by Recipe Volume:')
  for rank, (country, count) in enumerate(cuisine_counts.head(20).items(), 1):
    pct = (count / classified_count) * 100
    print(f'  {rank:2d}. {country:<24}: {count:>6,} ({pct:>5.2f}%)')

  # Interaction & user metrics on classified recipes
  classified_recipe_ids = set(recipes_clean[cuisine_lengths > 0]['recipe_id'])
  classified_interactions = interactions_clean[
      interactions_clean['recipe_id'].isin(classified_recipe_ids)
  ]
  classified_users = set(classified_interactions['user_id'])

  print('\n--- INTERACTIONS & USERS (CLASSIFIED RECIPES) ---')
  print(
      f'Interactions on Classified Recipes : {len(classified_interactions):,}'
      f' (out of {len(interactions_clean):,})'
  )
  print(
      f'Unique Users on Classified Recipes : {len(classified_users):,} (out of'
      f' {len(set(interactions_clean["user_id"])):,})'
  )

  print('\n--- INTERACTIONS DATASET ---')
  print(f'Final Row Count        : {len(interactions_clean):,}')
  print(f'Duplicate Rows Dropped : {int_dupes}')
  print(f'Orphaned Recipe IDs    : {orphans}')

  print('\nRating Distribution:')
  for r, count in (
      interactions_clean['rating'].value_counts().sort_index().items()
  ):
    pct = (count / len(interactions_clean)) * 100
    print(f'  Rating {r}: {count:>8,} ({pct:>5.2f}%)')

  # File sizes
  rec_size = os.path.getsize(recipes_out) / (1024 * 1024)
  int_size = os.path.getsize(interactions_out) / (1024 * 1024)
  print('\n--- FINAL FILE SIZES ---')
  print(f'  {recipes_out:<36}: {rec_size:>6.1f} MB')
  print(f'  {interactions_out:<36}: {int_size:>6.1f} MB')
  print(f'  Total Workspace Data Size           : {rec_size + int_size:>6.1f} MB')

  print('\n' + '=' * 65)
  print('DATA CLEANING COMPLETE AND READY FOR MODELING')
  print('=' * 65)


if __name__ == '__main__':
  main()
