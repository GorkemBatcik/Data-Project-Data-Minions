-- DataMinions - Food.com Database Project
-- Import the cleaned CSV dataset into MySQL

CREATE DATABASE IF NOT EXISTS food_com;

USE food_com;

CREATE TABLE IF NOT EXISTS recipes (
    recipe_id INT PRIMARY KEY,
    name VARCHAR(500),
    ingredients JSON,
    n_ingredients INT,
    cuisine VARCHAR(100)
);

-- Enable local CSV import
SET GLOBAL local_infile = 1;

-- Replace the path with the location of recipes_clean.csv
LOAD DATA LOCAL INFILE 'C:/path/to/04_Data/recipes_clean.csv'
IGNORE
INTO TABLE recipes
FIELDS TERMINATED BY ','
OPTIONALLY ENCLOSED BY '"'
ESCAPED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 ROWS
(recipe_id, name, ingredients, n_ingredients, cuisine);

-- Verify imported records
SELECT COUNT(*) AS total_recipes
FROM recipes;

-- Disable local CSV import after completion
SET GLOBAL local_infile = 0;