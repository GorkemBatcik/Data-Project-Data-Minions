
# DataMinions – Food.com Database Project

## 1. Project Objective

The objective of this project is to explore the relationships
between recipes, ingredients and cuisines using relational
and graph databases.

The database component also supports the machine learning
objective of predicting a cuisine based on a list of ingredients.

## 2. Dataset

Source: Food.com recipe dataset.

The cleaned dataset contains the following attributes:

- recipe_id
- name
- ingredients
- n_ingredients
- cuisine

## 3. Relational Database – MySQL

The relational database is designed in Third Normal Form (3NF).

It consists of four tables:

- recipes
- cuisines
- ingredients
- recipe_ingredients

The many-to-many relationship between recipes and ingredients
is implemented using the recipe_ingredients junction table.

The relational design reduces data redundancy and improves
data consistency.

SQL queries demonstrate how multiple JOIN operations are
required to retrieve information across the different tables.

## 4. Graph Database – Neo4j

The graph database consists of three node types:

- Recipe
- Ingredient
- Cuisine

Two relationship types connect these nodes:

- (Recipe)-[:CONTAINS]->(Ingredient)
- (Recipe)-[:BELONGS_TO]->(Cuisine)

This structure allows direct exploration of relationships
between recipes, ingredients and cuisines.

## 5. Database Statistics

| Entity | Count |
|---|---:|
| Recipes | 63,543 |
| Cuisine records | 64 |
| Ingredients | 10,696 |
| Total graph nodes | 74,303 |
| BELONGS_TO relationships | 63,543 |
| CONTAINS relationships | 610,306 |
| Total graph relationships | 673,849 |

## 6. Project Structure

- 01_MySQL: SQL scripts and relational database diagram.
- 02_Neo4j: Python import script and Cypher queries.
- 03_Visualisations: Graph visualisations in SVG format.
- 04_Data: Cleaned Food.com dataset.

## 7. Software Requirements

- MySQL Server
- MySQL Workbench
- Neo4j Desktop
- Python 3

Required Python packages:

pip install mysql-connector-python neo4j

## 8. Reproduction Instructions

### MySQL

1. Open import_csv.sql.
2. Update the CSV file path.
3. Enable LOCAL INFILE support in the MySQL client.
4. Execute import_csv.sql.
5. Execute create_schema.sql.
6. Execute populate_database.sql.
7. Execute validation.sql.
8. Explore the database using research_queries.sql.

### Neo4j

1. Create and start a local Neo4j database.
2. Execute the uniqueness constraints from graph_validation.cypher.
3. Adjust the connection settings in import_to_neo4j.py if needed.
4. Run the Python import script:

   python import_to_neo4j.py

5. Enter the MySQL and Neo4j passwords when prompted.
6. Execute the validation queries from graph_validation.cypher.
7. Explore the graph using graph_queries.cypher.

## 9. Graph Visualisations

The visualisations demonstrate:

- Small, medium and large graph structures.
- Relationships between bananas, recipes and cuisines.
- Dutch cuisine and its ingredients.
- Relationships across different cuisines.
- Ingredient patterns relevant to cuisine prediction.

The SVG format allows high-quality zooming and exploration.

## 10. Connection to Machine Learning

The graph database provides insight into the relationships
between ingredients and cuisines.

These relationships are relevant to the machine learning
task of predicting cuisine from ingredients.

The graph visualisations describe patterns in the dataset,
rather than explaining the internal predictions of the model.

## 11. Known Limitations

- Some cuisine names contain trailing whitespace or newline
  characters, resulting in duplicate cuisine categories.
- Graph visualisations may display only a subset of the
  complete database due to visualisation limits.
- Matching database counts confirms consistency in record
  totals but does not guarantee complete data equivalence.
- The complete reproduction procedure has not yet been
  independently tested from a fresh installation.

## 12. Team

DataMinions
