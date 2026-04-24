#!/usr/bin/env python3
"""
Amazon Product Knowledge Graph Builder

Parses amazon-meta.txt and builds a Neo4j KG with:
- Clear edges: IN_CATEGORY, PARENT_CATEGORY, REVIEWED
- Vague edges: SIMILAR, RELATED_TO, POPULAR_IN, RECOMMENDED_WITH, INFLUENCES

Usage:
    # Parse data only (creates CSV files)
    python build_amazon_kg.py --parse-only
    
    # Build KG in Neo4j
    python build_amazon_kg.py --neo4j-uri bolt://localhost:7687 --neo4j-password your_password
    
    # Full pipeline
    python build_amazon_kg.py --neo4j-uri bolt://localhost:7687 --neo4j-password your_password --parse
"""

import argparse
import csv
import gzip
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class Product:
    id: int
    asin: str
    title: str = ""
    group: str = ""
    salesrank: int = -1
    similar_asins: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)  # Full category paths
    avg_rating: float = 0.0
    review_count: int = 0
    discontinued: bool = False

@dataclass
class Review:
    product_asin: str
    customer_id: str
    rating: int
    date: str
    votes: int
    helpful: int

@dataclass
class Category:
    id: int
    name: str
    level: int
    path: str
    parent_id: Optional[int] = None

# ============================================================================
# Parser
# ============================================================================

class AmazonMetaParser:
    """Parses amazon-meta.txt into structured data"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.products: Dict[str, Product] = {}  # asin -> Product
        self.reviews: List[Review] = []
        self.categories: Dict[int, Category] = {}  # id -> Category
        self.category_hierarchy: Dict[int, int] = {}  # child_id -> parent_id
        
    def parse(self, limit: Optional[int] = None) -> None:
        """Parse the amazon-meta.txt file"""
        logger.info(f"Parsing {self.filepath}...")
        
        # Handle gzipped or plain text
        if self.filepath.endswith('.gz'):
            opener = lambda: gzip.open(self.filepath, 'rt', encoding='utf-8', errors='replace')
        else:
            opener = lambda: open(self.filepath, 'r', encoding='utf-8', errors='replace')
        
        current_product = None
        in_reviews = False
        product_count = 0
        
        with opener() as f:
            for line in f:
                line = line.rstrip('\n')
                
                # New product
                if line.startswith('Id:'):
                    if current_product and not current_product.discontinued:
                        self.products[current_product.asin] = current_product
                        product_count += 1
                        if limit and product_count >= limit:
                            break
                        if product_count % 50000 == 0:
                            logger.info(f"  Parsed {product_count} products...")
                    
                    product_id = int(line.split(':')[1].strip())
                    current_product = Product(id=product_id, asin="")
                    in_reviews = False
                    
                elif current_product:
                    # ASIN
                    if line.startswith('ASIN:'):
                        current_product.asin = line.split(':')[1].strip()
                    
                    # Discontinued
                    elif 'discontinued product' in line.lower():
                        current_product.discontinued = True
                    
                    # Title
                    elif line.strip().startswith('title:'):
                        current_product.title = line.split('title:', 1)[1].strip()
                    
                    # Group
                    elif line.strip().startswith('group:'):
                        current_product.group = line.split('group:', 1)[1].strip()
                    
                    # Salesrank
                    elif line.strip().startswith('salesrank:'):
                        try:
                            current_product.salesrank = int(line.split(':')[1].strip())
                        except ValueError:
                            pass
                    
                    # Similar products
                    elif line.strip().startswith('similar:'):
                        parts = line.split()
                        if len(parts) > 2:
                            # Format: similar: 5 ASIN1 ASIN2 ...
                            current_product.similar_asins = parts[2:]
                    
                    # Categories
                    elif line.strip().startswith('|'):
                        # Parse category path like |Books[283155]|Subjects[1000]|...
                        self._parse_category_path(line.strip(), current_product)
                    
                    # Reviews section
                    elif line.strip().startswith('reviews:'):
                        in_reviews = True
                        # Parse: reviews: total: X downloaded: Y avg rating: Z
                        match = re.search(r'avg rating:\s*([\d.]+)', line)
                        if match:
                            current_product.avg_rating = float(match.group(1))
                        match = re.search(r'total:\s*(\d+)', line)
                        if match:
                            current_product.review_count = int(match.group(1))
                    
                    # Individual review
                    elif in_reviews and 'cutomer:' in line:  # Note: typo in original data
                        self._parse_review(line, current_product.asin)
        
        # Don't forget the last product
        if current_product and not current_product.discontinued:
            self.products[current_product.asin] = current_product
        
        logger.info(f"Parsed {len(self.products)} products, {len(self.reviews)} reviews, {len(self.categories)} categories")
    
    def _parse_category_path(self, path: str, product: Product) -> None:
        """Parse a category path and extract category hierarchy"""
        # Example: |Books[283155]|Subjects[1000]|Religion & Spirituality[22]|...
        product.categories.append(path)
        
        parts = path.split('|')
        parent_id = None
        
        for i, part in enumerate(parts):
            if not part:
                continue
            
            # Extract name and ID: "Books[283155]"
            match = re.match(r'(.+?)\[(\d+)\]', part)
            if match:
                name = match.group(1).strip()
                cat_id = int(match.group(2))
                
                if cat_id not in self.categories:
                    self.categories[cat_id] = Category(
                        id=cat_id,
                        name=name,
                        level=i,
                        path='|'.join(p for p in parts[:i+1] if p),
                        parent_id=parent_id
                    )
                
                if parent_id is not None:
                    self.category_hierarchy[cat_id] = parent_id
                
                parent_id = cat_id
    
    def _parse_review(self, line: str, asin: str) -> None:
        """Parse a single review line"""
        # Format: 2000-7-28  cutomer: A2JW67OY8U6HHK  rating: 5  votes:  10  helpful:   9
        try:
            # Extract date
            date_match = re.match(r'\s*(\d{4}-\d{1,2}-\d{1,2})', line)
            date = date_match.group(1) if date_match else ""
            
            # Extract customer
            customer_match = re.search(r'cutomer:\s*(\S+)', line)
            customer_id = customer_match.group(1) if customer_match else ""
            
            # Extract rating
            rating_match = re.search(r'rating:\s*(\d+)', line)
            rating = int(rating_match.group(1)) if rating_match else 0
            
            # Extract votes
            votes_match = re.search(r'votes:\s*(\d+)', line)
            votes = int(votes_match.group(1)) if votes_match else 0
            
            # Extract helpful
            helpful_match = re.search(r'helpful:\s*(\d+)', line)
            helpful = int(helpful_match.group(1)) if helpful_match else 0
            
            if customer_id and asin:
                self.reviews.append(Review(
                    product_asin=asin,
                    customer_id=customer_id,
                    rating=rating,
                    date=date,
                    votes=votes,
                    helpful=helpful
                ))
        except Exception as e:
            logger.debug(f"Failed to parse review: {line[:100]}... - {e}")

# ============================================================================
# CSV Exporter
# ============================================================================

class CSVExporter:
    """Exports parsed data to CSV files for Neo4j import"""
    
    def __init__(self, output_dir: str, parser: AmazonMetaParser):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.parser = parser
        
    def export_all(self) -> None:
        """Export all CSV files"""
        logger.info(f"Exporting CSV files to {self.output_dir}...")
        
        self.export_products()
        self.export_categories()
        self.export_customers()
        self.export_reviews()
        self.export_similar_edges()
        self.export_in_category_edges()
        self.export_parent_category_edges()
        
        # Vague edges
        self.export_related_to_edges()
        self.export_popular_in_edges()
        self.export_recommended_with_edges()
        self.export_influences_edges()
        
        logger.info("CSV export complete!")
    
    def export_products(self) -> None:
        """Export products.csv"""
        filepath = self.output_dir / 'products.csv'
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'asin', 'title', 'group', 'salesrank', 'avg_rating', 'review_count'])
            
            for p in self.parser.products.values():
                writer.writerow([
                    p.id, p.asin, p.title, p.group, 
                    p.salesrank if p.salesrank >= 0 else '',
                    p.avg_rating, p.review_count
                ])
        
        logger.info(f"  Exported {len(self.parser.products)} products")
    
    def export_categories(self) -> None:
        """Export categories.csv"""
        filepath = self.output_dir / 'categories.csv'
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'name', 'level', 'path'])
            
            for c in self.parser.categories.values():
                writer.writerow([c.id, c.name, c.level, c.path])
        
        logger.info(f"  Exported {len(self.parser.categories)} categories")
    
    def export_customers(self) -> None:
        """Export customers.csv"""
        customers = set(r.customer_id for r in self.parser.reviews)
        
        filepath = self.output_dir / 'customers.csv'
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['customer_id'])
            for cid in customers:
                writer.writerow([cid])
        
        logger.info(f"  Exported {len(customers)} customers")
    
    def export_reviews(self) -> None:
        """Export reviews.csv (REVIEWED edges)"""
        filepath = self.output_dir / 'reviews.csv'
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['customer_id', 'product_asin', 'rating', 'date', 'votes', 'helpful'])
            
            for r in self.parser.reviews:
                writer.writerow([r.customer_id, r.product_asin, r.rating, r.date, r.votes, r.helpful])
        
        logger.info(f"  Exported {len(self.parser.reviews)} reviews")
    
    def export_similar_edges(self) -> None:
        """Export similar.csv (SIMILAR edges) - the vague edge!"""
        filepath = self.output_dir / 'similar.csv'
        count = 0
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['source_asin', 'target_asin'])
            
            for p in self.parser.products.values():
                for target_asin in p.similar_asins:
                    if target_asin in self.parser.products:
                        writer.writerow([p.asin, target_asin])
                        count += 1
        
        logger.info(f"  Exported {count} SIMILAR edges")
    
    def export_in_category_edges(self) -> None:
        """Export in_category.csv (IN_CATEGORY edges)"""
        filepath = self.output_dir / 'in_category.csv'
        count = 0
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['product_asin', 'category_id'])
            
            seen = set()
            for p in self.parser.products.values():
                for cat_path in p.categories:
                    # Extract all category IDs from path
                    for match in re.finditer(r'\[(\d+)\]', cat_path):
                        cat_id = int(match.group(1))
                        key = (p.asin, cat_id)
                        if key not in seen:
                            seen.add(key)
                            writer.writerow([p.asin, cat_id])
                            count += 1
        
        logger.info(f"  Exported {count} IN_CATEGORY edges")
    
    def export_parent_category_edges(self) -> None:
        """Export parent_category.csv (PARENT_CATEGORY edges)"""
        filepath = self.output_dir / 'parent_category.csv'
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['child_id', 'parent_id'])
            
            for child_id, parent_id in self.parser.category_hierarchy.items():
                writer.writerow([child_id, parent_id])
        
        logger.info(f"  Exported {len(self.parser.category_hierarchy)} PARENT_CATEGORY edges")
    
    # =========== VAGUE EDGES ===========
    
    def export_related_to_edges(self) -> None:
        """
        Export related_to.csv (RELATED_TO edges) - VAGUE!
        Combines: copurchased + category overlap + popularity bracket
        
        OPTIMIZED: Uses inverted index for category overlap instead of O(n²)
        """
        filepath = self.output_dir / 'related_to.csv'
        
        logger.info("    Building category index...")
        
        # Build leaf category -> products mapping (inverted index)
        cat_to_products: Dict[int, Set[str]] = defaultdict(set)
        product_leaf_cats: Dict[str, Set[int]] = defaultdict(set)
        
        for p in self.parser.products.values():
            for cat_path in p.categories:
                # Get last (leaf) category ID
                matches = list(re.finditer(r'\[(\d+)\]', cat_path))
                if matches:
                    leaf_id = int(matches[-1].group(1))
                    product_leaf_cats[p.asin].add(leaf_id)
                    cat_to_products[leaf_id].add(p.asin)
        
        # Build salesrank brackets
        salesrank_brackets: Dict[int, Set[str]] = defaultdict(set)
        for p in self.parser.products.values():
            if p.salesrank > 0:
                bracket = p.salesrank // 10000
                salesrank_brackets[bracket].add(p.asin)
        
        count = 0
        seen = set()
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['source_asin', 'target_asin', 'relation_type'])
            
            product_count = 0
            total_products = len(self.parser.products)
            
            for p in self.parser.products.values():
                product_count += 1
                if product_count % 100000 == 0:
                    logger.info(f"    Processing product {product_count}/{total_products}...")
                
                # 1. Copurchased (from similar)
                for target_asin in p.similar_asins:
                    if target_asin in self.parser.products:
                        key = tuple(sorted([p.asin, target_asin]))
                        if key not in seen:
                            seen.add(key)
                            writer.writerow([p.asin, target_asin, 'copurchased'])
                            count += 1
                
                # 2. Category overlap - use inverted index (MUCH faster)
                # Only sample a limited number per product to avoid explosion
                if len(product_leaf_cats[p.asin]) >= 2 and count < 3000000:
                    my_cats = product_leaf_cats[p.asin]
                    # Find candidate products that share at least one category
                    candidates: Dict[str, int] = defaultdict(int)
                    for cat_id in my_cats:
                        for other_asin in cat_to_products[cat_id]:
                            if other_asin != p.asin:
                                candidates[other_asin] += 1
                    
                    # Products sharing ≥2 categories
                    category_edges_added = 0
                    for other_asin, shared_count in candidates.items():
                        if shared_count >= 2 and category_edges_added < 3:  # Limit per product
                            key = tuple(sorted([p.asin, other_asin]))
                            if key not in seen:
                                seen.add(key)
                                writer.writerow([p.asin, other_asin, 'category'])
                                count += 1
                                category_edges_added += 1
                
                # 3. Popularity bracket (same 10K salesrank) - sample only
                if p.salesrank > 0:
                    bracket = p.salesrank // 10000
                    pop_edges_added = 0
                    for other_asin in salesrank_brackets[bracket]:
                        if other_asin != p.asin and pop_edges_added < 2:  # Limit per product
                            key = tuple(sorted([p.asin, other_asin]))
                            if key not in seen:
                                seen.add(key)
                                writer.writerow([p.asin, other_asin, 'popularity'])
                                count += 1
                                pop_edges_added += 1
        
        logger.info(f"  Exported {count} RELATED_TO edges")
    
    def export_popular_in_edges(self) -> None:
        """
        Export popular_in.csv (POPULAR_IN edges) - VAGUE!
        Product with salesrank < 100000 in their categories
        """
        filepath = self.output_dir / 'popular_in.csv'
        count = 0
        THRESHOLD = 100000
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['product_asin', 'category_id', 'rank_threshold'])
            
            seen = set()
            for p in self.parser.products.values():
                if 0 < p.salesrank < THRESHOLD:
                    for cat_path in p.categories:
                        for match in re.finditer(r'\[(\d+)\]', cat_path):
                            cat_id = int(match.group(1))
                            key = (p.asin, cat_id)
                            if key not in seen:
                                seen.add(key)
                                writer.writerow([p.asin, cat_id, THRESHOLD])
                                count += 1
        
        logger.info(f"  Exported {count} POPULAR_IN edges")
    
    def export_recommended_with_edges(self) -> None:
        """
        Export recommended_with.csv (RECOMMENDED_WITH edges) - VAGUE!
        Copurchased + both avg_rating >= 4.0 + same product group
        """
        filepath = self.output_dir / 'recommended_with.csv'
        count = 0
        RATING_THRESHOLD = 4.0
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['source_asin', 'target_asin'])
            
            seen = set()
            for p in self.parser.products.values():
                if p.avg_rating >= RATING_THRESHOLD:
                    for target_asin in p.similar_asins:
                        if target_asin in self.parser.products:
                            target = self.parser.products[target_asin]
                            # Same group + high rating
                            if (target.avg_rating >= RATING_THRESHOLD and 
                                target.group == p.group and p.group):
                                key = tuple(sorted([p.asin, target_asin]))
                                if key not in seen:
                                    seen.add(key)
                                    writer.writerow([p.asin, target_asin])
                                    count += 1
        
        logger.info(f"  Exported {count} RECOMMENDED_WITH edges")
    
    def export_influences_edges(self) -> None:
        """
        Export influences.csv (INFLUENCES edges) - VAGUE!
        Customer A wrote review that Customer B found helpful
        
        Note: We don't have direct "who voted helpful" data, so we approximate:
        If customer A has high helpful/votes ratio, they "influence" customers
        who reviewed the same products.
        """
        filepath = self.output_dir / 'influences.csv'
        
        # Build: product -> list of (customer, helpful_ratio)
        product_reviewers: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        
        for r in self.parser.reviews:
            if r.votes > 0:
                ratio = r.helpful / r.votes
                product_reviewers[r.product_asin].append((r.customer_id, ratio))
        
        count = 0
        seen = set()
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['source_customer', 'target_customer', 'strength'])
            
            # For each product, high-ratio reviewers "influence" others
            for product_asin, reviewers in product_reviewers.items():
                if len(reviewers) < 2:
                    continue
                
                # Sort by helpful ratio
                reviewers.sort(key=lambda x: -x[1])
                
                # Top reviewer influences others who reviewed same product
                for i, (influencer, ratio) in enumerate(reviewers[:3]):  # Top 3
                    if ratio < 0.5:
                        continue
                    for j, (target, _) in enumerate(reviewers):
                        if i != j:
                            key = (influencer, target)
                            if key not in seen and count < 2000000:  # Limit
                                seen.add(key)
                                writer.writerow([influencer, target, round(ratio, 2)])
                                count += 1
        
        logger.info(f"  Exported {count} INFLUENCES edges")

# ============================================================================
# Neo4j Builder
# ============================================================================

class Neo4jBuilder:
    """Builds the KG in Neo4j from CSV files"""
    
    def __init__(self, uri: str, user: str, password: str, csv_dir: str):
        try:
            from neo4j import GraphDatabase
        except ImportError:
            logger.error("neo4j package not installed. Run: pip install neo4j")
            sys.exit(1)
        
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.csv_dir = Path(csv_dir)
        
    def close(self):
        self.driver.close()
    
    def build(self, clear_existing: bool = False) -> None:
        """Build the full KG"""
        logger.info("Building Neo4j Knowledge Graph...")
        
        with self.driver.session() as session:
            if clear_existing:
                logger.info("  Clearing existing data...")
                session.run("MATCH (n) DETACH DELETE n")
            
            self._create_constraints(session)
            self._create_indexes(session)
            self._load_nodes(session)
            self._load_edges(session)
        
        logger.info("Neo4j KG build complete!")
    
    def _create_constraints(self, session) -> None:
        """Create uniqueness constraints"""
        logger.info("  Creating constraints...")
        
        constraints = [
            "CREATE CONSTRAINT product_asin IF NOT EXISTS FOR (p:Product) REQUIRE p.asin IS UNIQUE",
            "CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (c:Customer) REQUIRE c.customer_id IS UNIQUE",
        ]
        
        for c in constraints:
            try:
                session.run(c)
            except Exception as e:
                logger.warning(f"    Constraint may already exist: {e}")
    
    def _create_indexes(self, session) -> None:
        """Create indexes for performance"""
        logger.info("  Creating indexes...")
        
        indexes = [
            "CREATE INDEX product_group IF NOT EXISTS FOR (p:Product) ON (p.group)",
            "CREATE INDEX product_salesrank IF NOT EXISTS FOR (p:Product) ON (p.salesrank)",
            "CREATE INDEX category_name IF NOT EXISTS FOR (c:Category) ON (c.name)",
        ]
        
        for idx in indexes:
            try:
                session.run(idx)
            except Exception as e:
                logger.warning(f"    Index may already exist: {e}")
    
    def _load_nodes(self, session) -> None:
        """Load all node types"""
        
        # Products
        logger.info("  Loading Product nodes...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            CREATE (p:Product {
                id: toInteger(row.id),
                asin: row.asin,
                title: row.title,
                group: row.group,
                salesrank: CASE WHEN row.salesrank = '' THEN -1 ELSE toInteger(row.salesrank) END,
                avg_rating: toFloat(row.avg_rating),
                review_count: toInteger(row.review_count)
            })
        """, filepath=str(self.csv_dir / 'products.csv'))
        
        # Categories
        logger.info("  Loading Category nodes...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            CREATE (c:Category {
                id: toInteger(row.id),
                name: row.name,
                level: toInteger(row.level),
                path: row.path
            })
        """, filepath=str(self.csv_dir / 'categories.csv'))
        
        # Customers
        logger.info("  Loading Customer nodes...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            CREATE (c:Customer {
                customer_id: row.customer_id
            })
        """, filepath=str(self.csv_dir / 'customers.csv'))
    
    def _load_edges(self, session) -> None:
        """Load all edge types"""
        
        # REVIEWED
        logger.info("  Loading REVIEWED edges...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (c:Customer {customer_id: row.customer_id})
            MATCH (p:Product {asin: row.product_asin})
            CREATE (c)-[:REVIEWED {
                rating: toInteger(row.rating),
                date: row.date,
                votes: toInteger(row.votes),
                helpful: toInteger(row.helpful)
            }]->(p)
        """, filepath=str(self.csv_dir / 'reviews.csv'))
        
        # IN_CATEGORY
        logger.info("  Loading IN_CATEGORY edges...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (p:Product {asin: row.product_asin})
            MATCH (c:Category {id: toInteger(row.category_id)})
            CREATE (p)-[:IN_CATEGORY]->(c)
        """, filepath=str(self.csv_dir / 'in_category.csv'))
        
        # PARENT_CATEGORY
        logger.info("  Loading PARENT_CATEGORY edges...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (child:Category {id: toInteger(row.child_id)})
            MATCH (parent:Category {id: toInteger(row.parent_id)})
            CREATE (child)-[:PARENT_CATEGORY]->(parent)
        """, filepath=str(self.csv_dir / 'parent_category.csv'))
        
        # SIMILAR (vague!)
        logger.info("  Loading SIMILAR edges (⚠️ vague)...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (p1:Product {asin: row.source_asin})
            MATCH (p2:Product {asin: row.target_asin})
            CREATE (p1)-[:SIMILAR]->(p2)
        """, filepath=str(self.csv_dir / 'similar.csv'))
        
        # RELATED_TO (vague!)
        logger.info("  Loading RELATED_TO edges (⚠️ vague)...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (p1:Product {asin: row.source_asin})
            MATCH (p2:Product {asin: row.target_asin})
            CREATE (p1)-[:RELATED_TO {relation_type: row.relation_type}]->(p2)
        """, filepath=str(self.csv_dir / 'related_to.csv'))
        
        # POPULAR_IN (vague!)
        logger.info("  Loading POPULAR_IN edges (⚠️ vague)...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (p:Product {asin: row.product_asin})
            MATCH (c:Category {id: toInteger(row.category_id)})
            CREATE (p)-[:POPULAR_IN {rank_threshold: toInteger(row.rank_threshold)}]->(c)
        """, filepath=str(self.csv_dir / 'popular_in.csv'))
        
        # RECOMMENDED_WITH (vague!)
        logger.info("  Loading RECOMMENDED_WITH edges (⚠️ vague)...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (p1:Product {asin: row.source_asin})
            MATCH (p2:Product {asin: row.target_asin})
            CREATE (p1)-[:RECOMMENDED_WITH]->(p2)
        """, filepath=str(self.csv_dir / 'recommended_with.csv'))
        
        # INFLUENCES (vague!)
        logger.info("  Loading INFLUENCES edges (⚠️ vague)...")
        session.run("""
            LOAD CSV WITH HEADERS FROM 'file:///' + $filepath AS row
            MATCH (c1:Customer {customer_id: row.source_customer})
            MATCH (c2:Customer {customer_id: row.target_customer})
            CREATE (c1)-[:INFLUENCES {strength: toFloat(row.strength)}]->(c2)
        """, filepath=str(self.csv_dir / 'influences.csv'))

# ============================================================================
# Alternative: Batch Insert (faster for large datasets)
# ============================================================================

def generate_cypher_import_script(csv_dir: str, output_file: str) -> None:
    """Generate a Cypher script for importing via neo4j-admin or browser"""
    
    script = f"""// Amazon KG Import Script
// Run this in Neo4j Browser or via cypher-shell

// ============ CONSTRAINTS ============
CREATE CONSTRAINT product_asin IF NOT EXISTS FOR (p:Product) REQUIRE p.asin IS UNIQUE;
CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (c:Customer) REQUIRE c.customer_id IS UNIQUE;

// ============ INDEXES ============
CREATE INDEX product_group IF NOT EXISTS FOR (p:Product) ON (p.group);
CREATE INDEX product_salesrank IF NOT EXISTS FOR (p:Product) ON (p.salesrank);
CREATE INDEX category_name IF NOT EXISTS FOR (c:Category) ON (c.name);

// ============ LOAD NODES ============

// Products
LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/products.csv' AS row
CREATE (p:Product {{
    id: toInteger(row.id),
    asin: row.asin,
    title: row.title,
    group: row.group,
    salesrank: CASE WHEN row.salesrank = '' THEN -1 ELSE toInteger(row.salesrank) END,
    avg_rating: toFloat(row.avg_rating),
    review_count: toInteger(row.review_count)
}});

// Categories
LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/categories.csv' AS row
CREATE (c:Category {{
    id: toInteger(row.id),
    name: row.name,
    level: toInteger(row.level),
    path: row.path
}});

// Customers
LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/customers.csv' AS row
CREATE (c:Customer {{
    customer_id: row.customer_id
}});

// ============ LOAD EDGES ============

// REVIEWED (clear)
:auto LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/reviews.csv' AS row
CALL {{
    WITH row
    MATCH (c:Customer {{customer_id: row.customer_id}})
    MATCH (p:Product {{asin: row.product_asin}})
    CREATE (c)-[:REVIEWED {{
        rating: toInteger(row.rating),
        date: row.date,
        votes: toInteger(row.votes),
        helpful: toInteger(row.helpful)
    }}]->(p)
}} IN TRANSACTIONS OF 10000 ROWS;

// IN_CATEGORY (clear)
:auto LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/in_category.csv' AS row
CALL {{
    WITH row
    MATCH (p:Product {{asin: row.product_asin}})
    MATCH (c:Category {{id: toInteger(row.category_id)}})
    CREATE (p)-[:IN_CATEGORY]->(c)
}} IN TRANSACTIONS OF 10000 ROWS;

// PARENT_CATEGORY (clear)
LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/parent_category.csv' AS row
MATCH (child:Category {{id: toInteger(row.child_id)}})
MATCH (parent:Category {{id: toInteger(row.parent_id)}})
CREATE (child)-[:PARENT_CATEGORY]->(parent);

// SIMILAR (⚠️ VAGUE - co-purchased, NOT content-similar!)
:auto LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/similar.csv' AS row
CALL {{
    WITH row
    MATCH (p1:Product {{asin: row.source_asin}})
    MATCH (p2:Product {{asin: row.target_asin}})
    CREATE (p1)-[:SIMILAR]->(p2)
}} IN TRANSACTIONS OF 10000 ROWS;

// RELATED_TO (⚠️ VAGUE - mixed signals!)
:auto LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/related_to.csv' AS row
CALL {{
    WITH row
    MATCH (p1:Product {{asin: row.source_asin}})
    MATCH (p2:Product {{asin: row.target_asin}})
    CREATE (p1)-[:RELATED_TO {{relation_type: row.relation_type}}]->(p2)
}} IN TRANSACTIONS OF 10000 ROWS;

// POPULAR_IN (⚠️ VAGUE - salesrank, NOT rating!)
:auto LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/popular_in.csv' AS row
CALL {{
    WITH row
    MATCH (p:Product {{asin: row.product_asin}})
    MATCH (c:Category {{id: toInteger(row.category_id)}})
    CREATE (p)-[:POPULAR_IN {{rank_threshold: toInteger(row.rank_threshold)}}]->(c)
}} IN TRANSACTIONS OF 10000 ROWS;

// RECOMMENDED_WITH (⚠️ VAGUE - just filtered co-purchases!)
:auto LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/recommended_with.csv' AS row
CALL {{
    WITH row
    MATCH (p1:Product {{asin: row.source_asin}})
    MATCH (p2:Product {{asin: row.target_asin}})
    CREATE (p1)-[:RECOMMENDED_WITH]->(p2)
}} IN TRANSACTIONS OF 10000 ROWS;

// INFLUENCES (⚠️ VAGUE - review votes, NOT purchase influence!)
:auto LOAD CSV WITH HEADERS FROM 'file:///{csv_dir}/influences.csv' AS row
CALL {{
    WITH row
    MATCH (c1:Customer {{customer_id: row.source_customer}})
    MATCH (c2:Customer {{customer_id: row.target_customer}})
    CREATE (c1)-[:INFLUENCES {{strength: toFloat(row.strength)}}]->(c2)
}} IN TRANSACTIONS OF 10000 ROWS;

// ============ VERIFY ============
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count;
MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count;
"""
    
    with open(output_file, 'w') as f:
        f.write(script)
    
    logger.info(f"Generated Cypher import script: {output_file}")

# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Build Amazon Product KG for Atlas")
    
    parser.add_argument('--input', '-i', type=str, 
                        default='amazon-meta.txt',
                        help='Input file (amazon-meta.txt or .gz)')
    parser.add_argument('--output-dir', '-o', type=str,
                        default='amazon_kg_data',
                        help='Output directory for CSV files')
    parser.add_argument('--limit', '-l', type=int, default=None,
                        help='Limit number of products to parse (for testing)')
    
    # Parse-only mode
    parser.add_argument('--parse-only', action='store_true',
                        help='Only parse data and export CSVs, skip Neo4j')
    
    # Neo4j options
    parser.add_argument('--neo4j-uri', type=str, default='bolt://localhost:7687',
                        help='Neo4j URI')
    parser.add_argument('--neo4j-user', type=str, default='neo4j',
                        help='Neo4j username')
    parser.add_argument('--neo4j-password', type=str,
                        help='Neo4j password')
    parser.add_argument('--clear-neo4j', action='store_true',
                        help='Clear existing Neo4j data before import')
    
    # Generate script instead of direct import
    parser.add_argument('--generate-script', type=str, default=None,
                        help='Generate Cypher import script instead of direct import')
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = Path(__file__).parent
    input_path = script_dir / args.input if not Path(args.input).is_absolute() else Path(args.input)
    output_dir = script_dir / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    
    # Check input exists
    if not input_path.exists():
        # Try .gz version
        gz_path = Path(str(input_path) + '.gz')
        if gz_path.exists():
            input_path = gz_path
        else:
            logger.error(f"Input file not found: {input_path}")
            sys.exit(1)
    
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_dir}")
    
    # Parse
    meta_parser = AmazonMetaParser(str(input_path))
    meta_parser.parse(limit=args.limit)
    
    # Export CSVs
    exporter = CSVExporter(str(output_dir), meta_parser)
    exporter.export_all()
    
    # Generate Cypher script if requested
    if args.generate_script:
        generate_cypher_import_script(str(output_dir), args.generate_script)
    
    # Load into Neo4j if not parse-only
    if not args.parse_only and args.neo4j_password:
        builder = Neo4jBuilder(
            args.neo4j_uri,
            args.neo4j_user, 
            args.neo4j_password,
            str(output_dir)
        )
        try:
            builder.build(clear_existing=args.clear_neo4j)
        finally:
            builder.close()
    elif not args.parse_only and not args.neo4j_password:
        logger.info("\nTo load into Neo4j, run with --neo4j-password YOUR_PASSWORD")
        logger.info("Or use the generated Cypher script with --generate-script import.cypher")
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("BUILD COMPLETE!")
    logger.info("="*60)
    logger.info(f"Products:   {len(meta_parser.products):,}")
    logger.info(f"Categories: {len(meta_parser.categories):,}")
    logger.info(f"Reviews:    {len(meta_parser.reviews):,}")
    logger.info(f"CSV files:  {output_dir}")
    logger.info("\nVague edges created:")
    logger.info("  ⚠️  SIMILAR         - co-purchased (NOT content-similar)")
    logger.info("  ⚠️  RELATED_TO      - mixed signals (copurchased/category/popularity)")
    logger.info("  ⚠️  POPULAR_IN      - salesrank-based (NOT rating-based)")
    logger.info("  ⚠️  RECOMMENDED_WITH - filtered co-purchases (NOT smart recommendations)")
    logger.info("  ⚠️  INFLUENCES      - review votes (NOT purchase influence)")

if __name__ == '__main__':
    main()

