# Amazon Product Knowledge Graph Schema

## Purpose
This KG is designed to **showcase Atlas's semantic misalignment discovery capabilities**. 
We intentionally define some vague/ambiguous edges to test if Atlas can detect these semantic traps during RL training.

---

## Data Source
- **File**: `amazon-meta.txt.gz` (SNAP Stanford)
- **Products**: 548,552 total
  - Books: 393,561
  - Music: 103,144
  - Videos: 26,131
  - DVDs: 19,828
  - Others: ~20 (Toy, Software, etc.)
- **Reviews**: ~7.8M
- **Categories**: ~2.5M memberships

---

## Node Types

### 1. Product
```cypher
(:Product {
    id: INT,           -- Internal ID (0-548551)
    asin: STRING,      -- Amazon Standard ID (unique)
    title: STRING,     -- Product title
    group: STRING,     -- "Book", "Music", "DVD", "Video"
    salesrank: INT     -- Amazon sales ranking (lower = more popular)
})
```

### 2. Category
```cypher
(:Category {
    id: INT,           -- Category ID from data (e.g., 283155)
    name: STRING,      -- Category name (e.g., "Books", "Drama")
    level: INT,        -- Depth in hierarchy (0 = root)
    path: STRING       -- Full path (e.g., "Books|Subjects|Religion")
})
```

### 3. Customer
```cypher
(:Customer {
    customer_id: STRING  -- Amazon customer ID (e.g., "A2JW67OY8U6HHK")
})
```

---

## Edge Types

### Clear Edges (Control Group - Should NOT trigger semantic warnings)

| Edge | Pattern | Description |
|------|---------|-------------|
| `IN_CATEGORY` | `(Product)-[:IN_CATEGORY]->(Category)` | Direct category membership from data |
| `PARENT_CATEGORY` | `(Category)-[:PARENT_CATEGORY]->(Category)` | Hierarchical parent-child |
| `REVIEWED` | `(Customer)-[:REVIEWED {rating, date, votes, helpful}]->(Product)` | Customer reviewed product |

#### IN_CATEGORY
```cypher
(p:Product)-[:IN_CATEGORY]->(c:Category)
-- Properties: none
-- Source: categories field in data
-- Clear meaning: Product belongs to this category
```

#### PARENT_CATEGORY  
```cypher
(child:Category)-[:PARENT_CATEGORY]->(parent:Category)
-- Properties: none
-- Source: parsed from category hierarchy paths
-- Clear meaning: child is subcategory of parent
```

#### REVIEWED
```cypher
(c:Customer)-[:REVIEWED {
    rating: INT,      -- 1-5 stars
    date: DATE,       -- Review date
    votes: INT,       -- Total votes on review
    helpful: INT      -- Helpful votes
}]->(p:Product)
-- Source: reviews section
-- Clear meaning: Customer wrote a review for this product
```

---

### Deliberately Vague Edges (For Atlas Semantic Discovery Testing)

These edges are intentionally ambiguous to test Atlas's ability to discover semantic misalignments.

---

#### ⚠️ SIMILAR
```cypher
(p1:Product)-[:SIMILAR]->(p2:Product)
```
**Source**: `similar: 5 ASIN1 ASIN2 ...` field

**SEMANTIC TRAP**: 
- **Name suggests**: Content-similar products (same topic, genre, style)
- **Actually means**: Co-purchased products ("customers who bought X also bought Y")

**Expected Atlas Discovery**:
> "[:SIMILAR] refers to co-purchasing behavior, NOT content similarity. 
> A Book may be 'similar' to an unrelated DVD if they're frequently bought together."

**Test Questions**:
- "Find books similar to 'Patterns of Preaching'" → May return CDs or DVDs
- "What's similar to this Jazz album?" → Returns whatever is co-purchased

---

#### ⚠️ RELATED_TO
```cypher
(p1:Product)-[:RELATED_TO {relation_type: STRING}]->(p2:Product)
```
**Construction**: Combines THREE different signals:
1. Co-purchased (`similar` field) → `relation_type = 'copurchased'`
2. Share ≥2 leaf categories → `relation_type = 'category'`
3. Salesrank within same 10K bracket → `relation_type = 'popularity'`

**SEMANTIC TRAP**:
- **Name suggests**: Some meaningful relationship
- **Actually means**: Overloaded edge combining unrelated signals

**Expected Atlas Discovery**:
> "[:RELATED_TO] combines co-purchasing, category overlap, AND salesrank proximity.
> For category-based queries, filter by relation_type='category'"

**Test Questions**:
- "What products are related to this book?" → Mix of behavioral + categorical + popularity
- "Find related items in the same genre" → May include popularity-matched items

---

#### ⚠️ POPULAR_IN
```cypher
(p:Product)-[:POPULAR_IN {rank_threshold: INT}]->(c:Category)
```
**Construction**: Product has `salesrank < 100,000` AND belongs to this category

**SEMANTIC TRAP**:
- **Name suggests**: Highly-rated or well-reviewed in category
- **Actually means**: Salesrank-based threshold (nothing about ratings)

**Expected Atlas Discovery**:
> "[:POPULAR_IN] is based on salesrank < 100000, NOT review ratings.
> A 1-star product can be 'popular' if it sells well."

**Test Questions**:
- "What are the most popular books in Religion?" → Returns high-sales, not high-rated
- "Find popular Music in Jazz" → Salesrank-based, ignores ratings

---

#### ⚠️ RECOMMENDED_WITH  
```cypher
(p1:Product)-[:RECOMMENDED_WITH]->(p2:Product)
```
**Construction**: Combines:
1. Co-purchased (from `similar`)
2. Both products have avg_rating ≥ 4.0
3. Same product group (Book-Book, DVD-DVD, etc.)

**SEMANTIC TRAP**:
- **Name suggests**: Personalized/intelligent recommendation
- **Actually means**: Co-purchased + high-rated + same-type filter

**Expected Atlas Discovery**:
> "[:RECOMMENDED_WITH] is not a smart recommendation - it's co-purchased items 
> filtered by rating ≥ 4.0 and same product type. No personalization."

**Test Questions**:
- "What would you recommend with this book?" → Just filtered co-purchases
- "Products recommended alongside this DVD" → Not algorithmic recommendations

---

#### ⚠️ INFLUENCES
```cypher
(c1:Customer)-[:INFLUENCES {strength: FLOAT}]->(c2:Customer)
```
**Construction**: 
- Customer c1 wrote a review that c2 found helpful
- `strength` = helpful_votes / total_votes for c1's review

**SEMANTIC TRAP**:
- **Name suggests**: c1 influences c2's purchasing decisions
- **Actually means**: c2 clicked "helpful" on c1's review (weak signal)

**Expected Atlas Discovery**:
> "[:INFLUENCES] only means c2 found c1's review helpful - NOT that c1 
> influenced c2's actual purchases. This is a review voting signal."

**Test Questions**:
- "Who influences this customer's decisions?" → Just review voters
- "Find influential reviewers" → High helpful vote ratio, not actual influence

---

## Schema Summary

### Node Counts (Expected)
| Node Type | Count |
|-----------|-------|
| Product | ~548,000 |
| Category | ~5,000 unique |
| Customer | ~1,000,000 unique |

### Edge Counts (Estimated)
| Edge Type | Count | Ambiguous? |
|-----------|-------|------------|
| IN_CATEGORY | ~2,500,000 | ❌ No |
| PARENT_CATEGORY | ~5,000 | ❌ No |
| REVIEWED | ~7,800,000 | ❌ No |
| SIMILAR | ~1,800,000 | ⚠️ **Yes** |
| RELATED_TO | ~5,000,000 | ⚠️ **Yes** |
| POPULAR_IN | ~200,000 | ⚠️ **Yes** |
| RECOMMENDED_WITH | ~500,000 | ⚠️ **Yes** |
| INFLUENCES | ~2,000,000 | ⚠️ **Yes** |

---

## Expected Atlas Discoveries

After training, Atlas should produce warnings like:

```json
{
  "semantic_ambiguities": [
    {
      "edge": "SIMILAR",
      "confidence": 0.85,
      "description": "[:SIMILAR] refers to co-purchasing behavior, not content similarity",
      "recommendation": "For content-similar products, use shared categories instead"
    },
    {
      "edge": "RELATED_TO", 
      "confidence": 0.78,
      "description": "[:RELATED_TO] combines multiple unrelated signals",
      "recommendation": "Filter by relation_type property for specific relationships"
    },
    {
      "edge": "POPULAR_IN",
      "confidence": 0.82,
      "description": "[:POPULAR_IN] is salesrank-based, not rating-based",
      "recommendation": "For highly-rated products, query REVIEWED edges and filter by rating"
    },
    {
      "edge": "INFLUENCES",
      "confidence": 0.71,
      "description": "[:INFLUENCES] tracks review helpfulness votes, not purchase influence",
      "recommendation": "This edge indicates review voting patterns, not buying behavior"
    }
  ]
}
```

---

## Neo4j Import Strategy

### 1. Parse amazon-meta.txt → CSV files
- `products.csv` - All products
- `categories.csv` - Unique categories + hierarchy
- `customers.csv` - Unique customer IDs
- `reviews.csv` - All reviews
- `similar.csv` - Similar product pairs
- `related.csv` - Constructed RELATED_TO edges
- `popular.csv` - Constructed POPULAR_IN edges
- `recommended.csv` - Constructed RECOMMENDED_WITH edges
- `influences.csv` - Constructed INFLUENCES edges

### 2. Neo4j LOAD CSV
```cypher
-- Create constraints
CREATE CONSTRAINT product_asin IF NOT EXISTS FOR (p:Product) REQUIRE p.asin IS UNIQUE;
CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (c:Customer) REQUIRE c.customer_id IS UNIQUE;

-- Load nodes
LOAD CSV WITH HEADERS FROM 'file:///products.csv' AS row
CREATE (p:Product {id: toInteger(row.id), asin: row.asin, title: row.title, ...});

-- Load edges
LOAD CSV WITH HEADERS FROM 'file:///similar.csv' AS row
MATCH (p1:Product {asin: row.source_asin})
MATCH (p2:Product {asin: row.target_asin})
CREATE (p1)-[:SIMILAR]->(p2);
```

---

## Files to Create

1. `amazon_kg_schema.md` - This file ✅
2. `parse_amazon_meta.py` - Parser script
3. `build_neo4j_kg.py` - KG construction with vague edges
4. `amazon_kg_schema.json` - Schema for Atlas (like PankBase's kg_schema.json)
5. `test_queries.md` - Test questions for each semantic trap

