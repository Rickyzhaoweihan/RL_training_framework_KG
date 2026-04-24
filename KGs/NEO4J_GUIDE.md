# Neo4j Amazon KG Guide

This guide explains how to run Neo4j using Singularity on HPC and query it programmatically.

## Quick Start

```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/KGs

# 1. Start Neo4j server (Terminal 1)
singularity run \
  --bind amazon_kg_sample:/var/lib/neo4j/import \
  --bind neo4j_data:/data \
  --bind neo4j_logs:/logs \
  --bind neo4j_conf:/var/lib/neo4j/conf \
  --env NEO4J_AUTH=neo4j/amazon_kg_2024 \
  neo4j_5.15.0.sif

# 2. Import data (Terminal 2, after Neo4j starts)
python amazon_kg_sample/import_neo4j.py

# 3. Query the graph
python amazon_kg_sample/query_neo4j.py
```

---

## 1. Starting Neo4j Server with Singularity

### Prerequisites

```bash
# Pull the Neo4j image (only needed once)
singularity pull docker://neo4j:5.15.0

# Create required directories
mkdir -p neo4j_data neo4j_logs neo4j_conf neo4j_run
```

### Start Command

```bash
singularity run \
  --bind amazon_kg_sample:/var/lib/neo4j/import \
  --bind neo4j_data:/data \
  --bind neo4j_logs:/logs \
  --bind neo4j_conf:/var/lib/neo4j/conf \
  --env NEO4J_AUTH=neo4j/amazon_kg_2024 \
  neo4j_5.15.0.sif
```

### What the Bindings Do

| Binding | Purpose |
|---------|---------|
| `amazon_kg_sample:/var/lib/neo4j/import` | CSV files for LOAD CSV |
| `neo4j_data:/data` | Database storage (persistent) |
| `neo4j_logs:/logs` | Log files |
| `neo4j_conf:/var/lib/neo4j/conf` | Configuration |

### Connection Details

| Parameter | Value |
|-----------|-------|
| **Bolt URI** | `bolt://localhost:7687` |
| **HTTP** | `http://localhost:7474` |
| **Username** | `neo4j` |
| **Password** | `amazon_kg_2024` |

---

## 2. Importing Data

After Neo4j starts, run the import script:

```bash
python amazon_kg_sample/import_neo4j.py
```

This imports:
- **Nodes**: Products, Categories, Customers
- **Edges**: IN_CATEGORY, SIMILAR, REVIEWED, SUBCATEGORY_OF
- **Vague Edges**: POPULAR_IN, RELATED_TO, RECOMMENDED_WITH, INFLUENCES

---

## 3. Python API Usage

### Installation

```bash
pip install neo4j
```

### Basic Connection

```python
from neo4j import GraphDatabase

# Connect
driver = GraphDatabase.driver(
    "bolt://localhost:7687",
    auth=("neo4j", "amazon_kg_2024")
)

# Verify connection
driver.verify_connectivity()
print("Connected!")
```

### Running Cypher Queries

```python
def run_query(driver, cypher, parameters=None):
    """Execute a Cypher query and return results."""
    with driver.session() as session:
        result = session.run(cypher, parameters or {})
        return [record.data() for record in result]

# Example: Count all nodes
results = run_query(driver, """
    MATCH (n)
    RETURN labels(n)[0] AS type, count(*) AS count
    ORDER BY count DESC
""")
for r in results:
    print(f"{r['type']}: {r['count']}")
```

### Parameterized Queries (Safe from Injection)

```python
# Find products by group
results = run_query(driver, """
    MATCH (p:Product)
    WHERE p.group = $group AND p.avg_rating >= $min_rating
    RETURN p.title, p.avg_rating, p.salesrank
    ORDER BY p.salesrank
    LIMIT $limit
""", {
    "group": "Book",
    "min_rating": 4.5,
    "limit": 10
})
```

### Full API Example

```python
from neo4j import GraphDatabase
from typing import List, Dict, Any, Optional

class AmazonKGClient:
    """Client for querying Amazon Knowledge Graph."""
    
    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "amazon_kg_2024"
    ):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()
    
    def run_cypher(self, query: str, params: Dict = None) -> List[Dict]:
        """Execute Cypher query and return results as list of dicts."""
        with self.driver.session() as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]
    
    # ==================== Node Queries ====================
    
    def get_product(self, asin: str) -> Optional[Dict]:
        """Get a product by ASIN."""
        results = self.run_cypher("""
            MATCH (p:Product {asin: $asin})
            RETURN p
        """, {"asin": asin})
        return results[0]["p"] if results else None
    
    def search_products(
        self,
        group: str = None,
        min_rating: float = None,
        max_salesrank: int = None,
        limit: int = 10
    ) -> List[Dict]:
        """Search products with filters."""
        conditions = []
        params = {"limit": limit}
        
        if group:
            conditions.append("p.group = $group")
            params["group"] = group
        if min_rating:
            conditions.append("p.avg_rating >= $min_rating")
            params["min_rating"] = min_rating
        if max_salesrank:
            conditions.append("p.salesrank <= $max_salesrank")
            params["max_salesrank"] = max_salesrank
        
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        
        return self.run_cypher(f"""
            MATCH (p:Product)
            {where}
            RETURN p.asin AS asin, p.title AS title, p.group AS group,
                   p.avg_rating AS rating, p.salesrank AS salesrank
            ORDER BY p.salesrank
            LIMIT $limit
        """, params)
    
    def get_category(self, category_id: str) -> Optional[Dict]:
        """Get a category by ID."""
        results = self.run_cypher("""
            MATCH (c:Category {id: $id})
            RETURN c
        """, {"id": category_id})
        return results[0]["c"] if results else None
    
    # ==================== Relationship Queries ====================
    
    def get_similar_products(self, asin: str, limit: int = 10) -> List[Dict]:
        """Get products similar to a given product."""
        return self.run_cypher("""
            MATCH (p:Product {asin: $asin})-[:SIMILAR]->(similar:Product)
            RETURN similar.asin AS asin, similar.title AS title,
                   similar.avg_rating AS rating
            LIMIT $limit
        """, {"asin": asin, "limit": limit})
    
    def get_product_categories(self, asin: str) -> List[Dict]:
        """Get categories for a product."""
        return self.run_cypher("""
            MATCH (p:Product {asin: $asin})-[:IN_CATEGORY]->(c:Category)
            RETURN c.id AS id, c.name AS name, c.path AS path
        """, {"asin": asin})
    
    def get_product_reviews(self, asin: str, limit: int = 10) -> List[Dict]:
        """Get reviews for a product."""
        return self.run_cypher("""
            MATCH (c:Customer)-[r:REVIEWED]->(p:Product {asin: $asin})
            RETURN c.id AS customer, r.rating AS rating,
                   r.date AS date, r.votes AS votes, r.helpful AS helpful
            ORDER BY r.helpful DESC
            LIMIT $limit
        """, {"asin": asin, "limit": limit})
    
    # ==================== Vague Edge Queries ====================
    
    def get_popular_in_category(self, category_id: str, limit: int = 10) -> List[Dict]:
        """Get popular products in a category (uses POPULAR_IN vague edge)."""
        return self.run_cypher("""
            MATCH (p:Product)-[r:POPULAR_IN]->(c:Category {id: $category_id})
            RETURN p.asin AS asin, p.title AS title, p.salesrank AS salesrank
            ORDER BY p.salesrank
            LIMIT $limit
        """, {"category_id": category_id, "limit": limit})
    
    def get_recommended_with(self, asin: str, limit: int = 10) -> List[Dict]:
        """Get recommended products (uses RECOMMENDED_WITH vague edge)."""
        return self.run_cypher("""
            MATCH (p:Product {asin: $asin})-[:RECOMMENDED_WITH]-(rec:Product)
            RETURN rec.asin AS asin, rec.title AS title, rec.avg_rating AS rating
            LIMIT $limit
        """, {"asin": asin, "limit": limit})
    
    def get_related_products(self, asin: str, limit: int = 10) -> List[Dict]:
        """Get related products (uses RELATED_TO vague edge)."""
        return self.run_cypher("""
            MATCH (p:Product {asin: $asin})-[r:RELATED_TO]-(related:Product)
            RETURN related.asin AS asin, related.title AS title,
                   r.relation_type AS relation
            LIMIT $limit
        """, {"asin": asin, "limit": limit})
    
    def get_influential_reviewers(self, limit: int = 10) -> List[Dict]:
        """Get most influential customers (uses INFLUENCES vague edge)."""
        return self.run_cypher("""
            MATCH (c:Customer)-[i:INFLUENCES]->(other:Customer)
            RETURN c.id AS customer, count(other) AS influence_count,
                   avg(i.strength) AS avg_strength
            ORDER BY influence_count DESC
            LIMIT $limit
        """, {"limit": limit})
    
    # ==================== Graph Statistics ====================
    
    def get_node_counts(self) -> Dict[str, int]:
        """Get count of each node type."""
        results = self.run_cypher("""
            MATCH (n)
            RETURN labels(n)[0] AS type, count(*) AS count
        """)
        return {r["type"]: r["count"] for r in results}
    
    def get_relationship_counts(self) -> Dict[str, int]:
        """Get count of each relationship type."""
        results = self.run_cypher("""
            MATCH ()-[r]->()
            RETURN type(r) AS type, count(*) AS count
        """)
        return {r["type"]: r["count"] for r in results}


# ==================== Usage Example ====================

if __name__ == "__main__":
    with AmazonKGClient() as client:
        # Get statistics
        print("Node counts:", client.get_node_counts())
        print("Relationship counts:", client.get_relationship_counts())
        
        # Search products
        books = client.search_products(group="Book", min_rating=4.5, limit=5)
        print("\nTop rated books:")
        for b in books:
            print(f"  {b['title'][:50]}... (★{b['rating']})")
        
        # Get similar products
        if books:
            asin = books[0]["asin"]
            similar = client.get_similar_products(asin, limit=3)
            print(f"\nSimilar to '{books[0]['title'][:30]}...':")
            for s in similar:
                print(f"  - {s['title'][:50]}...")
```

---

## 4. Common Cypher Patterns

### Find Products by Category

```cypher
MATCH (p:Product)-[:IN_CATEGORY]->(c:Category)
WHERE c.name = 'Science Fiction'
RETURN p.title, p.avg_rating
ORDER BY p.avg_rating DESC
LIMIT 10
```

### Multi-hop Traversal

```cypher
MATCH (p:Product)-[:IN_CATEGORY]->(c:Category)-[:SUBCATEGORY_OF*1..3]->(parent:Category)
WHERE parent.name = 'Books'
RETURN DISTINCT p.title, c.name AS category
LIMIT 20
```

### Find Products by Customer Reviews

```cypher
MATCH (c:Customer)-[r:REVIEWED]->(p:Product)
WHERE r.rating >= 5 AND r.helpful > 10
RETURN p.title, count(c) AS five_star_reviews
ORDER BY five_star_reviews DESC
LIMIT 10
```

### Path Between Products

```cypher
MATCH path = shortestPath(
    (p1:Product {asin: 'ASIN1'})-[*..5]-(p2:Product {asin: 'ASIN2'})
)
RETURN path
```

### Aggregate Statistics

```cypher
MATCH (p:Product)
WHERE p.group IS NOT NULL
RETURN p.group AS group,
       count(*) AS total,
       avg(p.avg_rating) AS avg_rating,
       avg(p.review_count) AS avg_reviews
ORDER BY total DESC
```

---

## 5. Troubleshooting

### Connection Refused

```
neo4j.exceptions.ServiceUnavailable: Couldn't connect to localhost:7687
```

**Solution**: Make sure Neo4j is running in another terminal.

### File Not Found in LOAD CSV

```
Couldn't load the external resource at: file:///products.csv
```

**Solution**: Ensure the CSV directory is bound correctly:
```bash
--bind amazon_kg_sample:/var/lib/neo4j/import
```

### Permission Denied

**Solution**: Create writable directories before starting:
```bash
mkdir -p neo4j_data neo4j_logs neo4j_conf
chmod 755 neo4j_data neo4j_logs neo4j_conf
```

### Clear Database and Re-import

```python
# Clear all data
with driver.session() as session:
    session.run("MATCH (n) DETACH DELETE n")
```

Then run `import_neo4j.py` again.

---

## 6. Graph Schema

### Nodes

| Label | Properties |
|-------|------------|
| **Product** | asin, title, group, salesrank, avg_rating, review_count |
| **Category** | id, name, level, path |
| **Customer** | id |

### Relationships

| Type | From | To | Properties |
|------|------|-----|------------|
| IN_CATEGORY | Product | Category | - |
| SUBCATEGORY_OF | Category | Category | - |
| SIMILAR | Product | Product | - |
| REVIEWED | Customer | Product | rating, date, votes, helpful |
| **POPULAR_IN** (vague) | Product | Category | rank_threshold |
| **RECOMMENDED_WITH** (vague) | Product | Product | - |
| **RELATED_TO** (vague) | Product | Product | relation_type |
| **INFLUENCES** (vague) | Customer | Customer | strength |

---

## 7. Files Reference

| File | Purpose |
|------|---------|
| `neo4j_5.15.0.sif` | Singularity image |
| `neo4j_conf/neo4j.conf` | Configuration |
| `neo4j_data/` | Database storage |
| `amazon_kg_sample/` | CSV data files |
| `amazon_kg_sample/import_neo4j.py` | Import script |
| `amazon_kg_sample/query_neo4j.py` | Query/test script |

