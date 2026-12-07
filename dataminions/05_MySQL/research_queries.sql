USE food_com_3nf;

-- Research question 1:
-- Which ingredients are most frequently used in each cuisine?

SELECT
    c.cuisine_name,
    i.ingredient_name,
    COUNT(*) AS frequency
FROM recipes r
JOIN cuisines c
    ON r.cuisine_id = c.cuisine_id
JOIN recipe_ingredients ri
    ON r.recipe_id = ri.recipe_id
JOIN ingredients i
    ON ri.ingredient_id = i.ingredient_id
GROUP BY c.cuisine_name, i.ingredient_name
ORDER BY c.cuisine_name, frequency DESC;


-- Research question 2:
-- Which cuisines share the most ingredients?

SELECT
    c1.cuisine_name AS cuisine_1,
    c2.cuisine_name AS cuisine_2,
    COUNT(DISTINCT ri1.ingredient_id) AS shared_ingredients
FROM recipe_ingredients ri1
JOIN recipes r1
    ON ri1.recipe_id = r1.recipe_id
JOIN cuisines c1
    ON r1.cuisine_id = c1.cuisine_id
JOIN (
    SELECT DISTINCT r.cuisine_id, ri.ingredient_id
    FROM recipes r
    JOIN recipe_ingredients ri
        ON r.recipe_id = ri.recipe_id
) AS ri2
    ON ri1.ingredient_id = ri2.ingredient_id
JOIN cuisines c2
    ON ri2.cuisine_id = c2.cuisine_id
WHERE c1.cuisine_id < c2.cuisine_id
GROUP BY c1.cuisine_name, c2.cuisine_name
ORDER BY shared_ingredients DESC
LIMIT 20;


-- Research question 3:
-- Which ingredients are frequently used together
-- in Argentinian recipes?

SELECT
    c.cuisine_name,
    i1.ingredient_name AS ingredient_1,
    i2.ingredient_name AS ingredient_2,
    COUNT(*) AS frequency
FROM recipes r
JOIN cuisines c
    ON r.cuisine_id = c.cuisine_id
JOIN recipe_ingredients ri1
    ON r.recipe_id = ri1.recipe_id
JOIN recipe_ingredients ri2
    ON r.recipe_id = ri2.recipe_id
    AND ri1.ingredient_id < ri2.ingredient_id
JOIN ingredients i1
    ON ri1.ingredient_id = i1.ingredient_id
JOIN ingredients i2
    ON ri2.ingredient_id = i2.ingredient_id
WHERE c.cuisine_name = 'Argentina'
GROUP BY c.cuisine_name,
         i1.ingredient_name,
         i2.ingredient_name
ORDER BY frequency DESC
LIMIT 20;