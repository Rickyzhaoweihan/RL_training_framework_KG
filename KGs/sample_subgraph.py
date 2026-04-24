#!/usr/bin/env python3
"""
Balanced Subgraph Sampler for Amazon KG

Creates a smaller, balanced subgraph from the full Amazon KG CSV files.
Sampling strategy:
1. Proportional sampling by product group (Book, Music, DVD, Video)
2. Stratified by salesrank (popular + mid-tier + long-tail)
3. Ensures products have reviews (for customer/influence edges)
4. Follows SIMILAR edges to include connected products

Usage:
    python sample_subgraph.py --target-products 10000 --output-dir amazon_kg_sample
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_products(products_csv: Path) -> Dict[str, dict]:
    """Load products into a dict keyed by ASIN"""
    products = {}
    with open(products_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            products[row['asin']] = {
                'id': row['id'],
                'asin': row['asin'],
                'title': row['title'],
                'group': row['group'],
                'salesrank': int(row['salesrank']) if row['salesrank'] else -1,
                'avg_rating': float(row['avg_rating']) if row['avg_rating'] else 0.0,
                'review_count': int(row['review_count']) if row['review_count'] else 0,
            }
    return products


def load_similar_edges(similar_csv: Path) -> Dict[str, List[str]]:
    """Load similar edges as adjacency list"""
    similar = defaultdict(list)
    with open(similar_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            similar[row['source_asin']].append(row['target_asin'])
    return similar


def load_reviews(reviews_csv: Path) -> Tuple[Set[str], Dict[str, List[dict]]]:
    """Load reviews and return products with reviews + review data"""
    products_with_reviews = set()
    reviews_by_product = defaultdict(list)
    
    with open(reviews_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            asin = row['product_asin']
            products_with_reviews.add(asin)
            reviews_by_product[asin].append(row)
    
    return products_with_reviews, reviews_by_product


def stratified_sample(
    products: Dict[str, dict],
    products_with_reviews: Set[str],
    similar_edges: Dict[str, List[str]],
    target_count: int,
    seed: int = 42
) -> Set[str]:
    """
    Perform stratified sampling to get a balanced set of products.
    
    Strategy:
    - 40% from popular products (salesrank < 50000)
    - 30% from mid-tier (50000 <= salesrank < 200000)
    - 30% from long-tail (salesrank >= 200000 or no rank)
    - Proportional across product groups
    - Prioritize products with reviews
    - Include some similar products for connectivity
    """
    random.seed(seed)
    
    # Group products by type and popularity tier
    groups = defaultdict(lambda: {'popular': [], 'mid': [], 'tail': []})
    
    for asin, p in products.items():
        group = p['group'] if p['group'] else 'Other'
        rank = p['salesrank']
        
        # Prioritize products with reviews
        has_reviews = asin in products_with_reviews
        priority = 2 if has_reviews else 1
        
        if 0 < rank < 50000:
            groups[group]['popular'].extend([asin] * priority)
        elif 50000 <= rank < 200000:
            groups[group]['mid'].extend([asin] * priority)
        else:
            groups[group]['tail'].extend([asin] * priority)
    
    # Calculate distribution
    group_counts = {g: sum(len(t) for t in tiers.values()) for g, tiers in groups.items()}
    total = sum(group_counts.values())
    
    logger.info("Product distribution:")
    for g, c in sorted(group_counts.items(), key=lambda x: -x[1]):
        logger.info(f"  {g}: {c} ({100*c/total:.1f}%)")
    
    # Sample proportionally
    sampled = set()
    
    # Target per group (proportional)
    for group, tiers in groups.items():
        group_total = group_counts[group]
        group_target = int(target_count * group_total / total)
        
        # Tier targets: 40% popular, 30% mid, 30% tail
        tier_targets = {
            'popular': int(group_target * 0.4),
            'mid': int(group_target * 0.3),
            'tail': int(group_target * 0.3),
        }
        
        for tier, target in tier_targets.items():
            candidates = list(set(tiers[tier]))  # Dedupe
            if candidates:
                sample_size = min(target, len(candidates))
                sampled.update(random.sample(candidates, sample_size))
    
    logger.info(f"Initial sample: {len(sampled)} products")
    
    # Add some connected products (follow SIMILAR edges)
    connected = set()
    for asin in list(sampled)[:1000]:  # Sample from first 1000
        for neighbor in similar_edges.get(asin, [])[:2]:  # Max 2 neighbors
            if neighbor in products and neighbor not in sampled:
                connected.add(neighbor)
                if len(connected) >= target_count * 0.1:  # 10% from connections
                    break
        if len(connected) >= target_count * 0.1:
            break
    
    sampled.update(connected)
    logger.info(f"After adding connected: {len(sampled)} products")
    
    # Trim if over target
    if len(sampled) > target_count:
        sampled = set(random.sample(list(sampled), target_count))
    
    return sampled


def export_subgraph(
    input_dir: Path,
    output_dir: Path,
    sampled_products: Set[str],
    products: Dict[str, dict]
):
    """Export the subgraph CSVs"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Products
    logger.info("Exporting products...")
    with open(output_dir / 'products.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'asin', 'title', 'group', 'salesrank', 'avg_rating', 'review_count'])
        for asin in sampled_products:
            p = products[asin]
            writer.writerow([p['id'], p['asin'], p['title'], p['group'], 
                           p['salesrank'] if p['salesrank'] >= 0 else '',
                           p['avg_rating'], p['review_count']])
    logger.info(f"  Exported {len(sampled_products)} products")
    
    # 2. Similar edges (within sampled products)
    logger.info("Exporting SIMILAR edges...")
    count = 0
    with open(output_dir / 'similar.csv', 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        writer.writerow(['source_asin', 'target_asin'])
        with open(input_dir / 'similar.csv', 'r', encoding='utf-8') as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                if row['source_asin'] in sampled_products and row['target_asin'] in sampled_products:
                    writer.writerow([row['source_asin'], row['target_asin']])
                    count += 1
    logger.info(f"  Exported {count} SIMILAR edges")
    
    # 3. Reviews (only for sampled products)
    logger.info("Exporting REVIEWED edges...")
    sampled_customers = set()
    review_count = 0
    with open(output_dir / 'reviews.csv', 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        writer.writerow(['customer_id', 'product_asin', 'rating', 'date', 'votes', 'helpful'])
        with open(input_dir / 'reviews.csv', 'r', encoding='utf-8') as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                if row['product_asin'] in sampled_products:
                    writer.writerow([row['customer_id'], row['product_asin'], 
                                   row['rating'], row['date'], row['votes'], row['helpful']])
                    sampled_customers.add(row['customer_id'])
                    review_count += 1
    logger.info(f"  Exported {review_count} reviews")
    
    # 4. Customers
    logger.info("Exporting customers...")
    with open(output_dir / 'customers.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['customer_id'])
        for cid in sampled_customers:
            writer.writerow([cid])
    logger.info(f"  Exported {len(sampled_customers)} customers")
    
    # 5. Categories (only those referenced by sampled products)
    logger.info("Exporting categories and IN_CATEGORY edges...")
    sampled_categories = set()
    in_cat_count = 0
    
    # First pass: find which categories are used
    with open(input_dir / 'in_category.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['product_asin'] in sampled_products:
                sampled_categories.add(row['category_id'])
    
    # Export IN_CATEGORY
    with open(output_dir / 'in_category.csv', 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        writer.writerow(['product_asin', 'category_id'])
        with open(input_dir / 'in_category.csv', 'r', encoding='utf-8') as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                if row['product_asin'] in sampled_products:
                    writer.writerow([row['product_asin'], row['category_id']])
                    in_cat_count += 1
    logger.info(f"  Exported {in_cat_count} IN_CATEGORY edges")
    
    # Export categories
    with open(output_dir / 'categories.csv', 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        writer.writerow(['id', 'name', 'level', 'path'])
        with open(input_dir / 'categories.csv', 'r', encoding='utf-8') as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                if row['id'] in sampled_categories:
                    writer.writerow([row['id'], row['name'], row['level'], row['path']])
    logger.info(f"  Exported {len(sampled_categories)} categories")
    
    # 6. PARENT_CATEGORY (within sampled categories)
    logger.info("Exporting PARENT_CATEGORY edges...")
    parent_count = 0
    with open(output_dir / 'parent_category.csv', 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        writer.writerow(['child_id', 'parent_id'])
        with open(input_dir / 'parent_category.csv', 'r', encoding='utf-8') as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                if row['child_id'] in sampled_categories and row['parent_id'] in sampled_categories:
                    writer.writerow([row['child_id'], row['parent_id']])
                    parent_count += 1
    logger.info(f"  Exported {parent_count} PARENT_CATEGORY edges")
    
    # 7. RELATED_TO (within sampled products) - if exists
    related_path = input_dir / 'related_to.csv'
    if related_path.exists():
        logger.info("Exporting RELATED_TO edges...")
        related_count = 0
        with open(output_dir / 'related_to.csv', 'w', newline='', encoding='utf-8') as fout:
            writer = csv.writer(fout)
            writer.writerow(['source_asin', 'target_asin', 'relation_type'])
            with open(related_path, 'r', encoding='utf-8') as fin:
                reader = csv.DictReader(fin)
                for row in reader:
                    if row['source_asin'] in sampled_products and row['target_asin'] in sampled_products:
                        writer.writerow([row['source_asin'], row['target_asin'], row['relation_type']])
                        related_count += 1
        logger.info(f"  Exported {related_count} RELATED_TO edges")
    
    # 8. Generate VAGUE edges for subgraph
    logger.info("Generating vague edges for subgraph...")
    generate_vague_edges_for_sample(output_dir, sampled_products, products, sampled_customers)


def generate_vague_edges_for_sample(
    output_dir: Path,
    sampled_products: Set[str],
    products: Dict[str, dict],
    sampled_customers: Set[str]
):
    """Generate the vague edges for the sampled subgraph"""
    
    # POPULAR_IN: products with salesrank < 100000
    logger.info("  Generating POPULAR_IN edges...")
    popular_count = 0
    
    # Load categories for sampled products
    product_categories = defaultdict(set)
    with open(output_dir / 'in_category.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            product_categories[row['product_asin']].add(row['category_id'])
    
    with open(output_dir / 'popular_in.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['product_asin', 'category_id', 'rank_threshold'])
        for asin in sampled_products:
            p = products[asin]
            if 0 < p['salesrank'] < 100000:
                for cat_id in product_categories[asin]:
                    writer.writerow([asin, cat_id, 100000])
                    popular_count += 1
    logger.info(f"    {popular_count} POPULAR_IN edges")
    
    # RECOMMENDED_WITH: similar + both high-rated + same group
    logger.info("  Generating RECOMMENDED_WITH edges...")
    rec_count = 0
    seen = set()
    with open(output_dir / 'recommended_with.csv', 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        writer.writerow(['source_asin', 'target_asin'])
        with open(output_dir / 'similar.csv', 'r', encoding='utf-8') as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                src, tgt = row['source_asin'], row['target_asin']
                if src in products and tgt in products:
                    p1, p2 = products[src], products[tgt]
                    if (p1['avg_rating'] >= 4.0 and p2['avg_rating'] >= 4.0 and
                        p1['group'] == p2['group'] and p1['group']):
                        key = tuple(sorted([src, tgt]))
                        if key not in seen:
                            seen.add(key)
                            writer.writerow([src, tgt])
                            rec_count += 1
    logger.info(f"    {rec_count} RECOMMENDED_WITH edges")
    
    # INFLUENCES: customers who reviewed same products
    logger.info("  Generating INFLUENCES edges...")
    
    # Build product -> reviewers with helpful ratio
    product_reviewers = defaultdict(list)
    with open(output_dir / 'reviews.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            votes = int(row['votes']) if row['votes'] else 0
            helpful = int(row['helpful']) if row['helpful'] else 0
            if votes > 0:
                ratio = helpful / votes
                product_reviewers[row['product_asin']].append((row['customer_id'], ratio))
    
    inf_count = 0
    seen = set()
    with open(output_dir / 'influences.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['source_customer', 'target_customer', 'strength'])
        
        for asin, reviewers in product_reviewers.items():
            if len(reviewers) < 2:
                continue
            reviewers.sort(key=lambda x: -x[1])
            
            # Top reviewers influence others
            for i, (influencer, ratio) in enumerate(reviewers[:2]):
                if ratio < 0.5:
                    continue
                for j, (target, _) in enumerate(reviewers):
                    if i != j:
                        key = (influencer, target)
                        if key not in seen:
                            seen.add(key)
                            writer.writerow([influencer, target, round(ratio, 2)])
                            inf_count += 1
                            if inf_count >= 50000:  # Limit for sample
                                break
                if inf_count >= 50000:
                    break
            if inf_count >= 50000:
                break
    
    logger.info(f"    {inf_count} INFLUENCES edges")


def main():
    parser = argparse.ArgumentParser(description="Create balanced subgraph from Amazon KG")
    parser.add_argument('--input-dir', '-i', type=str, default='amazon_kg_data',
                        help='Input directory with full KG CSVs')
    parser.add_argument('--output-dir', '-o', type=str, default='amazon_kg_sample',
                        help='Output directory for sampled KG')
    parser.add_argument('--target-products', '-n', type=int, default=10000,
                        help='Target number of products to sample')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = Path(__file__).parent
    input_dir = script_dir / args.input_dir
    output_dir = script_dir / args.output_dir
    
    logger.info(f"Input: {input_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Target products: {args.target_products}")
    
    # Load data
    logger.info("Loading products...")
    products = load_products(input_dir / 'products.csv')
    logger.info(f"  Loaded {len(products)} products")
    
    logger.info("Loading similar edges...")
    similar_edges = load_similar_edges(input_dir / 'similar.csv')
    logger.info(f"  Loaded edges for {len(similar_edges)} products")
    
    logger.info("Loading reviews...")
    products_with_reviews, _ = load_reviews(input_dir / 'reviews.csv')
    logger.info(f"  {len(products_with_reviews)} products have reviews")
    
    # Sample
    logger.info("\nPerforming stratified sampling...")
    sampled = stratified_sample(
        products, products_with_reviews, similar_edges,
        args.target_products, args.seed
    )
    
    # Analyze sample
    logger.info("\nSample composition:")
    group_counts = defaultdict(int)
    tier_counts = {'popular': 0, 'mid': 0, 'tail': 0}
    for asin in sampled:
        p = products[asin]
        group_counts[p['group'] if p['group'] else 'Other'] += 1
        rank = p['salesrank']
        if 0 < rank < 50000:
            tier_counts['popular'] += 1
        elif 50000 <= rank < 200000:
            tier_counts['mid'] += 1
        else:
            tier_counts['tail'] += 1
    
    for g, c in sorted(group_counts.items(), key=lambda x: -x[1]):
        logger.info(f"  {g}: {c} ({100*c/len(sampled):.1f}%)")
    logger.info(f"\nPopularity tiers:")
    for t, c in tier_counts.items():
        logger.info(f"  {t}: {c} ({100*c/len(sampled):.1f}%)")
    
    # Export
    logger.info("\nExporting subgraph...")
    export_subgraph(input_dir, output_dir, sampled, products)
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("SUBGRAPH COMPLETE!")
    logger.info("="*60)
    logger.info(f"Products: {len(sampled)}")
    logger.info(f"Output: {output_dir}")
    logger.info("\nFiles created:")
    for f in sorted(output_dir.glob('*.csv')):
        size_kb = f.stat().st_size / 1024
        logger.info(f"  {f.name}: {size_kb:.1f} KB")


if __name__ == '__main__':
    main()


