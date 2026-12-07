
import mysql.connector
from neo4j import GraphDatabase
from getpass import getpass

# Connect to MySQL
mysql_connection = mysql.connector.connect(
    host="localhost",
    port=3306,
    user="root",
    password=getpass("MySQL password: "),
    database="food_com_3nf"
)

cursor = mysql_connection.cursor(dictionary=True)

# Connect to Neo4j
driver = GraphDatabase.driver(
    "neo4j://127.0.0.1:7687",
    auth=("neo4j", getpass("Neo4j password: "))
)

driver.verify_connectivity()

print("Connected to MySQL and Neo4j!")

# Import data in batches
def import_data(label, sql, cypher):
    print(f"\nImporting {label}...")

    cursor.execute(sql)
    total = 0

    with driver.session(database="neo4j") as session:
        while True:
            rows = cursor.fetchmany(5000)

            if not rows:
                break

            session.run(cypher, rows=rows).consume()

            total += len(rows)
            print(f"{label}: {total} processed")

    print(f"Completed: {label} ({total})")


# 1. Cuisine nodes
import_data(
    "Cuisines",
    "SELECT * FROM cuisines",
    """
    UNWIND $rows AS row
    MERGE (c:Cuisine {cuisine_id: row.cuisine_id})
    SET c.cuisine_name = row.cuisine_name
    """
)

# 2. Ingredient nodes
import_data(
    "Ingredients",
    "SELECT * FROM ingredients",
    """
    UNWIND $rows AS row
    MERGE (i:Ingredient {ingredient_id: row.ingredient_id})
    SET i.ingredient_name = row.ingredient_name
    """
)

# 3. Recipe nodes
import_data(
    "Recipes",
    "SELECT * FROM recipes",
    """
    UNWIND $rows AS row
    MERGE (r:Recipe {recipe_id: row.recipe_id})
    SET r.name = row.name
    """
)

# 4. BELONGS_TO relationships
import_data(
    "BELONGS_TO relationships",
    "SELECT recipe_id, cuisine_id FROM recipes",
    """
    UNWIND $rows AS row
    MATCH (r:Recipe {recipe_id: row.recipe_id})
    MATCH (c:Cuisine {cuisine_id: row.cuisine_id})
    MERGE (r)-[:BELONGS_TO]->(c)
    """
)

# 5. CONTAINS relationships
import_data(
    "CONTAINS relationships",
    "SELECT * FROM recipe_ingredients",
    """
    UNWIND $rows AS row
    MATCH (r:Recipe {recipe_id: row.recipe_id})
    MATCH (i:Ingredient {ingredient_id: row.ingredient_id})
    MERGE (r)-[:CONTAINS]->(i)
    """
)

cursor.close()
mysql_connection.close()
driver.close()

print("\nAll imports completed successfully!")
