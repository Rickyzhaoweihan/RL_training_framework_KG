#!/usr/bin/env python3
"""
Neo4j Setup and Import Script for Amazon KG Sample

This script:
1. Generates Cypher import commands for the CSV files
2. Can start a Neo4j Docker container
3. Can run the import commands

Usage:
    # Generate import script only
    python setup_neo4j.py --generate-only
    
    # Start Neo4j and import (requires Docker)
    python setup_neo4j.py --start-neo4j --import-data
    
    # Just import to existing Neo4j
    python setup_neo4j.py --import-data --neo4j-uri bolt://localhost:7687
"""

import argparse
import subprocess
import time
from pathlib import Path
import os

# Neo4j connection defaults
DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_PASSWORD = "amazon_kg_2024"
DEFAULT_PORT_HTTP = 7474
DEFAULT_PORT_BOLT = 7687


def generate_import_cypher(csv_dir: Path, output_file: Path = None) -> str:
    """Generate Cypher commands to import all CSV files."""
    
    # Use file:// URLs for local files
    csv_path = csv_dir.absolute()
    
    cypher = f"""
// ============================================================
// Amazon KG Import Script
// Generated for: {csv_dir}
// ============================================================

// Clear existing data (optional - uncomment if needed)
// MATCH (n) DETACH DELETE n;

// ------------------------------------------------------------
// 1. Create Constraints and Indexes (for performance)
// ------------------------------------------------------------

CREATE CONSTRAINT product_asin IF NOT EXISTS FOR (p:Product) REQUIRE p.asin IS UNIQUE;
CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (c:Customer) REQUIRE c.id IS UNIQUE;

CREATE INDEX product_group IF NOT EXISTS FOR (p:Product) ON (p.group);
CREATE INDEX product_salesrank IF NOT EXISTS FOR (p:Product) ON (p.salesrank);
CREATE INDEX category_name IF NOT EXISTS FOR (c:Category) ON (c.name);

// ------------------------------------------------------------
// 2. Import Products
// ------------------------------------------------------------

LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/products.csv' AS row
CREATE (p:Product {{
    id: row.id,
    asin: row.asin,
    title: row.title,
    group: row.group,
    salesrank: toInteger(row.salesrank),
    avg_rating: toFloat(row.avg_rating),
    review_count: toInteger(row.review_count)
}});

// ------------------------------------------------------------
// 3. Import Categories
// ------------------------------------------------------------

LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/categories.csv' AS row
CREATE (c:Category {{
    id: row.id,
    name: row.name,
    level: toInteger(row.level),
    path: row.path
}});

// ------------------------------------------------------------
// 4. Import Customers
// ------------------------------------------------------------

LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/customers.csv' AS row
CREATE (c:Customer {{
    id: row.customer_id
}});

// ------------------------------------------------------------
// 5. Create IN_CATEGORY edges (Product -> Category)
// ------------------------------------------------------------

LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/in_category.csv' AS row
MATCH (p:Product {{asin: row.product_asin}})
MATCH (c:Category {{id: row.category_id}})
CREATE (p)-[:IN_CATEGORY]->(c);

// ------------------------------------------------------------
// 6. Create PARENT_CATEGORY edges (Category hierarchy)
// ------------------------------------------------------------

LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/parent_category.csv' AS row
MATCH (child:Category {{id: row.child_id}})
MATCH (parent:Category {{id: row.parent_id}})
CREATE (child)-[:SUBCATEGORY_OF]->(parent);

// ------------------------------------------------------------
// 7. Create SIMILAR edges (Product -> Product)
// ------------------------------------------------------------

LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/similar.csv' AS row
MATCH (p1:Product {{asin: row.source_asin}})
MATCH (p2:Product {{asin: row.target_asin}})
CREATE (p1)-[:SIMILAR]->(p2);

// ------------------------------------------------------------
// 8. Create REVIEWED_BY edges (Product <- Customer)
// ------------------------------------------------------------

LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/reviews.csv' AS row
MATCH (p:Product {{asin: row.product_asin}})
MATCH (c:Customer {{id: row.customer_id}})
CREATE (c)-[:REVIEWED {{
    rating: toInteger(row.rating),
    date: row.date,
    votes: toInteger(row.votes),
    helpful: toInteger(row.helpful)
}}]->(p);

// ------------------------------------------------------------
// 9. Create VAGUE edges (for Atlas semantic discovery testing)
// ------------------------------------------------------------

// POPULAR_IN (vague: based on salesrank threshold)
LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/popular_in.csv' AS row
MATCH (p:Product {{asin: row.product_asin}})
MATCH (c:Category {{id: row.category_id}})
CREATE (p)-[:POPULAR_IN {{rank_threshold: toInteger(row.rank_threshold)}}]->(c);

// RECOMMENDED_WITH (vague: similar + high-rated + same group)
LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/recommended_with.csv' AS row
MATCH (p1:Product {{asin: row.source_asin}})
MATCH (p2:Product {{asin: row.target_asin}})
CREATE (p1)-[:RECOMMENDED_WITH]->(p2);

// RELATED_TO (vague: same category)
LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/related_to.csv' AS row
MATCH (p1:Product {{asin: row.source_asin}})
MATCH (p2:Product {{asin: row.target_asin}})
CREATE (p1)-[:RELATED_TO {{relation_type: row.relation_type}}]->(p2);

// INFLUENCES (vague: helpful reviewer -> other reviewers)
LOAD CSV WITH HEADERS FROM 'file:///{csv_path}/influences.csv' AS row
MATCH (c1:Customer {{id: row.source_customer}})
MATCH (c2:Customer {{id: row.target_customer}})
CREATE (c1)-[:INFLUENCES {{strength: toFloat(row.strength)}}]->(c2);

// ------------------------------------------------------------
// 10. Summary Query
// ------------------------------------------------------------

// Run these to verify import:
// MATCH (n) RETURN labels(n)[0] AS type, count(*) AS count;
// MATCH ()-[r]->() RETURN type(r) AS rel_type, count(*) AS count;
"""
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write(cypher)
        print(f"Generated import script: {output_file}")
    
    return cypher


def generate_docker_compose(data_dir: Path, output_file: Path) -> str:
    """Generate docker-compose.yml for Neo4j."""
    
    compose = f"""version: '3.8'

services:
  neo4j:
    image: neo4j:5.15.0
    container_name: amazon_kg_neo4j
    ports:
      - "{DEFAULT_PORT_HTTP}:7474"
      - "{DEFAULT_PORT_BOLT}:7687"
    environment:
      - NEO4J_AUTH={DEFAULT_NEO4J_USER}/{DEFAULT_NEO4J_PASSWORD}
      - NEO4J_PLUGINS=["apoc"]
      - NEO4J_apoc_export_file_enabled=true
      - NEO4J_apoc_import_file_enabled=true
      - NEO4J_apoc_import_file_use__neo4j__config=true
      - NEO4J_dbms_security_procedures_unrestricted=apoc.*
      - NEO4J_server_config_strict__validation_enabled=false
    volumes:
      - ./neo4j_data:/data
      - ./neo4j_logs:/logs
      - {data_dir.absolute()}:/var/lib/neo4j/import
    restart: unless-stopped

# To use:
#   docker-compose up -d
#   
# Access Neo4j Browser at: http://localhost:{DEFAULT_PORT_HTTP}
# Bolt connection: bolt://localhost:{DEFAULT_PORT_BOLT}
# Username: {DEFAULT_NEO4J_USER}
# Password: {DEFAULT_NEO4J_PASSWORD}
"""
    
    with open(output_file, 'w') as f:
        f.write(compose)
    print(f"Generated docker-compose.yml: {output_file}")
    
    return compose


def generate_shell_import_script(csv_dir: Path, output_file: Path) -> str:
    """Generate a shell script to import data using cypher-shell."""
    
    csv_path = csv_dir.absolute()
    
    script = f"""#!/bin/bash
# Amazon KG Import Script
# Run this after Neo4j is started

NEO4J_URI="${{NEO4J_URI:-bolt://localhost:7687}}"
NEO4J_USER="${{NEO4J_USER:-neo4j}}"
NEO4J_PASSWORD="${{NEO4J_PASSWORD:-amazon_kg_2024}}"
CSV_DIR="{csv_path}"

echo "Importing Amazon KG data into Neo4j..."
echo "URI: $NEO4J_URI"
echo "CSV Dir: $CSV_DIR"

# Function to run Cypher
run_cypher() {{
    cypher-shell -a "$NEO4J_URI" -u "$NEO4J_USER" -p "$NEO4J_PASSWORD" "$1"
}}

# Create constraints
echo "Creating constraints..."
run_cypher "CREATE CONSTRAINT product_asin IF NOT EXISTS FOR (p:Product) REQUIRE p.asin IS UNIQUE;"
run_cypher "CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE;"
run_cypher "CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (c:Customer) REQUIRE c.id IS UNIQUE;"

# Import Products
echo "Importing products..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/products.csv' AS row
CREATE (p:Product {{
    id: row.id, asin: row.asin, title: row.title, group: row.group,
    salesrank: toInteger(row.salesrank), avg_rating: toFloat(row.avg_rating),
    review_count: toInteger(row.review_count)
}});
"

# Import Categories
echo "Importing categories..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/categories.csv' AS row
CREATE (c:Category {{id: row.id, name: row.name, level: toInteger(row.level), path: row.path}});
"

# Import Customers  
echo "Importing customers..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/customers.csv' AS row
CREATE (c:Customer {{id: row.customer_id}});
"

# Import edges
echo "Importing IN_CATEGORY edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/in_category.csv' AS row
MATCH (p:Product {{asin: row.product_asin}})
MATCH (c:Category {{id: row.category_id}})
CREATE (p)-[:IN_CATEGORY]->(c);
"

echo "Importing SUBCATEGORY_OF edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/parent_category.csv' AS row
MATCH (child:Category {{id: row.child_id}})
MATCH (parent:Category {{id: row.parent_id}})
CREATE (child)-[:SUBCATEGORY_OF]->(parent);
"

echo "Importing SIMILAR edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/similar.csv' AS row
MATCH (p1:Product {{asin: row.source_asin}})
MATCH (p2:Product {{asin: row.target_asin}})
CREATE (p1)-[:SIMILAR]->(p2);
"

echo "Importing REVIEWED edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/reviews.csv' AS row
MATCH (p:Product {{asin: row.product_asin}})
MATCH (c:Customer {{id: row.customer_id}})
CREATE (c)-[:REVIEWED {{rating: toInteger(row.rating), date: row.date, votes: toInteger(row.votes), helpful: toInteger(row.helpful)}}]->(p);
"

echo "Importing POPULAR_IN edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/popular_in.csv' AS row
MATCH (p:Product {{asin: row.product_asin}})
MATCH (c:Category {{id: row.category_id}})
CREATE (p)-[:POPULAR_IN {{rank_threshold: toInteger(row.rank_threshold)}}]->(c);
"

echo "Importing RECOMMENDED_WITH edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/recommended_with.csv' AS row
MATCH (p1:Product {{asin: row.source_asin}})
MATCH (p2:Product {{asin: row.target_asin}})
CREATE (p1)-[:RECOMMENDED_WITH]->(p2);
"

echo "Importing RELATED_TO edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/related_to.csv' AS row
MATCH (p1:Product {{asin: row.source_asin}})
MATCH (p2:Product {{asin: row.target_asin}})
CREATE (p1)-[:RELATED_TO {{relation_type: row.relation_type}}]->(p2);
"

echo "Importing INFLUENCES edges..."
run_cypher "
LOAD CSV WITH HEADERS FROM 'file:///$CSV_DIR/influences.csv' AS row
MATCH (c1:Customer {{id: row.source_customer}})
MATCH (c2:Customer {{id: row.target_customer}})
CREATE (c1)-[:INFLUENCES {{strength: toFloat(row.strength)}}]->(c2);
"

echo ""
echo "Import complete! Verifying..."
run_cypher "MATCH (n) RETURN labels(n)[0] AS type, count(*) AS count ORDER BY count DESC;"
run_cypher "MATCH ()-[r]->() RETURN type(r) AS rel_type, count(*) AS count ORDER BY count DESC;"
"""
    
    with open(output_file, 'w') as f:
        f.write(script)
    os.chmod(output_file, 0o755)
    print(f"Generated import script: {output_file}")
    
    return script


def main():
    parser = argparse.ArgumentParser(description="Setup Neo4j and import Amazon KG")
    parser.add_argument('--csv-dir', type=str, default='amazon_kg_sample',
                        help='Directory containing CSV files')
    parser.add_argument('--generate-only', action='store_true',
                        help='Only generate scripts, do not start Neo4j')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for generated files (default: same as csv-dir)')
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    csv_dir = script_dir / args.csv_dir
    output_dir = Path(args.output_dir) if args.output_dir else csv_dir
    
    if not csv_dir.exists():
        print(f"Error: CSV directory not found: {csv_dir}")
        return
    
    print(f"CSV Directory: {csv_dir}")
    print(f"Output Directory: {output_dir}")
    print("=" * 60)
    
    # Generate all scripts
    generate_import_cypher(csv_dir, output_dir / 'import.cypher')
    generate_docker_compose(csv_dir, output_dir / 'docker-compose.yml')
    generate_shell_import_script(csv_dir, output_dir / 'import.sh')
    
    # Also create a simple Python import script
    csv_abs_path = csv_dir.absolute()
    python_script = f'''#!/usr/bin/env python3
"""
Python script to import Amazon KG into Neo4j using the neo4j driver.

Usage:
    pip install neo4j
    python import_neo4j.py
"""

from neo4j import GraphDatabase
from pathlib import Path
import time

URI = "bolt://localhost:7687"
USER = "neo4j"
PASSWORD = "amazon_kg_2024"
CSV_DIR = Path("{csv_abs_path}")

def run_import():
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    
    queries = [
        # Constraints
        ("Creating constraints...", [
            "CREATE CONSTRAINT product_asin IF NOT EXISTS FOR (p:Product) REQUIRE p.asin IS UNIQUE",
            "CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (c:Customer) REQUIRE c.id IS UNIQUE",
        ]),
        
        # Nodes
        ("Importing products...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/products.csv' AS row
            CREATE (p:Product {{{{
                id: row.id, asin: row.asin, title: row.title, group: row.group,
                salesrank: toInteger(row.salesrank), avg_rating: toFloat(row.avg_rating),
                review_count: toInteger(row.review_count)
            }}}})
        """]),
        
        ("Importing categories...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/categories.csv' AS row
            CREATE (c:Category {{{{id: row.id, name: row.name, level: toInteger(row.level), path: row.path}}}})
        """]),
        
        ("Importing customers...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/customers.csv' AS row
            CREATE (c:Customer {{{{id: row.customer_id}}}})
        """]),
        
        # Edges
        ("Importing IN_CATEGORY edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/in_category.csv' AS row
            MATCH (p:Product {{{{asin: row.product_asin}}}})
            MATCH (c:Category {{{{id: row.category_id}}}})
            CREATE (p)-[:IN_CATEGORY]->(c)
        """]),
        
        ("Importing SUBCATEGORY_OF edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/parent_category.csv' AS row
            MATCH (child:Category {{{{id: row.child_id}}}})
            MATCH (parent:Category {{{{id: row.parent_id}}}})
            CREATE (child)-[:SUBCATEGORY_OF]->(parent)
        """]),
        
        ("Importing SIMILAR edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/similar.csv' AS row
            MATCH (p1:Product {{{{asin: row.source_asin}}}})
            MATCH (p2:Product {{{{asin: row.target_asin}}}})
            CREATE (p1)-[:SIMILAR]->(p2)
        """]),
        
        ("Importing REVIEWED edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/reviews.csv' AS row
            MATCH (p:Product {{{{asin: row.product_asin}}}})
            MATCH (c:Customer {{{{id: row.customer_id}}}})
            CREATE (c)-[:REVIEWED {{{{rating: toInteger(row.rating), date: row.date, votes: toInteger(row.votes), helpful: toInteger(row.helpful)}}}}]->(p)
        """]),
        
        ("Importing POPULAR_IN edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/popular_in.csv' AS row
            MATCH (p:Product {{{{asin: row.product_asin}}}})
            MATCH (c:Category {{{{id: row.category_id}}}})
            CREATE (p)-[:POPULAR_IN {{{{rank_threshold: toInteger(row.rank_threshold)}}}}]->(c)
        """]),
        
        ("Importing RECOMMENDED_WITH edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/recommended_with.csv' AS row
            MATCH (p1:Product {{{{asin: row.source_asin}}}})
            MATCH (p2:Product {{{{asin: row.target_asin}}}})
            CREATE (p1)-[:RECOMMENDED_WITH]->(p2)
        """]),
        
        ("Importing RELATED_TO edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/related_to.csv' AS row
            MATCH (p1:Product {{{{asin: row.source_asin}}}})
            MATCH (p2:Product {{{{asin: row.target_asin}}}})
            CREATE (p1)-[:RELATED_TO {{{{relation_type: row.relation_type}}}}]->(p2)
        """]),
        
        ("Importing INFLUENCES edges...", [f"""
            LOAD CSV WITH HEADERS FROM 'file:///{{CSV_DIR}}/influences.csv' AS row
            MATCH (c1:Customer {{{{id: row.source_customer}}}})
            MATCH (c2:Customer {{{{id: row.target_customer}}}})
            CREATE (c1)-[:INFLUENCES {{{{strength: toFloat(row.strength)}}}}]->(c2)
        """]),
    ]
    
    with driver.session() as session:
        for msg, query_list in queries:
            print(msg)
            for q in query_list:
                try:
                    session.run(q)
                except Exception as e:
                    print(f"  Warning: {{e}}")
    
    # Verify
    print("\\nVerifying import...")
    with driver.session() as session:
        result = session.run("MATCH (n) RETURN labels(n)[0] AS type, count(*) AS count ORDER BY count DESC")
        print("\\nNodes:")
        for record in result:
            print(f"  {{record['type']}}: {{record['count']:,}}")
        
        result = session.run("MATCH ()-[r]->() RETURN type(r) AS rel_type, count(*) AS count ORDER BY count DESC")
        print("\\nRelationships:")
        for record in result:
            print(f"  {{record['rel_type']}}: {{record['count']:,}}")
    
    driver.close()
    print("\\nDone!")

if __name__ == '__main__':
    run_import()
'''
    
    with open(output_dir / 'import_neo4j.py', 'w') as f:
        f.write(python_script)
    print(f"Generated Python import script: {output_dir / 'import_neo4j.py'}")
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETE!")
    print("=" * 60)
    print(f"""
Generated files:
  - import.cypher      : Raw Cypher commands (for Neo4j Browser)
  - docker-compose.yml : Docker Compose file to start Neo4j
  - import.sh          : Shell script for cypher-shell import
  - import_neo4j.py    : Python script using neo4j driver

To get started:

Option 1: Docker (Recommended)
  cd {output_dir}
  docker-compose up -d
  # Wait 30 seconds for Neo4j to start
  # Then open http://localhost:7474 in browser
  # Login: neo4j / amazon_kg_2024
  # Copy/paste commands from import.cypher

Option 2: Python driver
  pip install neo4j
  python {output_dir}/import_neo4j.py

Option 3: cypher-shell
  ./import.sh

Neo4j Browser: http://localhost:7474
Bolt URI: bolt://localhost:7687
Username: neo4j
Password: amazon_kg_2024
""")


if __name__ == '__main__':
    main()

