USE food_com_3nf;

-- 1. Count records in each table
SELECT 'Cuisines' AS table_name, COUNT(*) AS total
FROM cuisines
UNION ALL
SELECT 'Recipes', COUNT(*)
FROM recipes
UNION ALL
SELECT 'Ingredients', COUNT(*)
FROM ingredients
UNION ALL
SELECT 'Recipe_ingredients', COUNT(*)
FROM recipe_ingredients;

-- 2. Check recipes without ingredients
SELECT COUNT(*) AS recipes_without_ingredients
FROM recipes r
LEFT JOIN recipe_ingredients ri
    ON r.recipe_id = ri.recipe_id
WHERE ri.recipe_id IS NULL;

-- 3. Check recipes without a cuisine
SELECT COUNT(*) AS recipes_without_cuisine
FROM recipes r
LEFT JOIN cuisines c
    ON r.cuisine_id = c.cuisine_id
WHERE c.cuisine_id IS NULL;

-- 4. Compare the number of recipes
SELECT
    (SELECT COUNT(*) FROM food_com.recipes
     WHERE recipe_id > 0) AS original_recipes,
    (SELECT COUNT(*) FROM recipes) AS normalized_recipes;

-- 5. Compare ingredient counts per recipe
SELECT r.recipe_id,
       r.n_ingredients AS original_count,
       COUNT(ri.ingredient_id) AS normalized_count
FROM food_com.recipes r
JOIN recipes nr ON r.recipe_id = nr.recipe_id
LEFT JOIN recipe_ingredients ri
    ON nr.recipe_id = ri.recipe_id
GROUP BY r.recipe_id, r.n_ingredients
HAVING original_count <> normalized_count;