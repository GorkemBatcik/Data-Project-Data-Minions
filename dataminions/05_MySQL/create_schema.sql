CREATE DATABASE IF NOT EXISTS food_com_3nf;

USE food_com_3nf;

CREATE TABLE cuisines (
    cuisine_id INT AUTO_INCREMENT PRIMARY KEY,
    cuisine_name VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE ingredients (
    ingredient_id INT AUTO_INCREMENT PRIMARY KEY,
    ingredient_name VARCHAR(255) NOT NULL UNIQUE
);

CREATE TABLE recipes (
    recipe_id INT PRIMARY KEY,
    name VARCHAR(500) NOT NULL,
    cuisine_id INT NOT NULL,
    FOREIGN KEY (cuisine_id)
        REFERENCES cuisines(cuisine_id)
);

CREATE TABLE recipe_ingredients (
    recipe_id INT,
    ingredient_id INT,
    PRIMARY KEY (recipe_id, ingredient_id),
    FOREIGN KEY (recipe_id)
        REFERENCES recipes(recipe_id),
    FOREIGN KEY (ingredient_id)
        REFERENCES ingredients(ingredient_id)
);