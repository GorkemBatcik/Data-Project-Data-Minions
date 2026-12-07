USE food_com_3nf;

-- 1. Populate cuisines
INSERT INTO cuisines (cuisine_name)
SELECT DISTINCT TRIM(cuisine)
FROM food_com.recipes
WHERE cuisine IS NOT NULL
AND TRIM(cuisine) <> '';

-- 2. Populate recipes
INSERT INTO recipes (recipe_id, name, cuisine_id)
SELECT r.recipe_id, r.name, c.cuisine_id
FROM food_com.recipes r
JOIN cuisines c
    ON TRIM(r.cuisine) = c.cuisine_name;

-- 3. Populate ingredients
INSERT INTO ingredients (ingredient_name)
SELECT DISTINCT TRIM(j.ingredient)
FROM food_com.recipes r
JOIN JSON_TABLE(
    r.ingredients,
    '$[*]' COLUMNS (
        ingredient VARCHAR(255) PATH '$'
    )
) AS j
WHERE r.recipe_id > 0
AND TRIM(j.ingredient) <> '';

-- 4. Populate recipe_ingredients
INSERT INTO recipe_ingredients (recipe_id, ingredient_id)
SELECT DISTINCT r.recipe_id, i.ingredient_id
FROM food_com.recipes r
JOIN recipes nr
    ON r.recipe_id = nr.recipe_id
JOIN JSON_TABLE(
    r.ingredients,
    '$[*]' COLUMNS (
        ingredient VARCHAR(255) PATH '$'
    )
) AS j
JOIN ingredients i
    ON TRIM(j.ingredient) = i.ingredient_name;