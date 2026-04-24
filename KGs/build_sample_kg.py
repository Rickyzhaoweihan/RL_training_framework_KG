#!/usr/bin/env python3
"""
Build a Balanced Sample KG Directly from amazon-meta.txt

Instead of building the full KG then sampling, this script:
1. Streams through amazon-meta.txt
2. Collects products with balanced sampling (by group, popularity tier)
3. Only keeps related entities (categories, customers, similar products)
4. Exports directly to CSVs

Much faster than building full KG first!

Usage:
    python build_sample_kg.py --target 10000 --output-dir amazon_kg_sample
"""

import argparse
import csv
import gzip
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_amazon_meta(filepath: str, target_products: int = 10000, seed: int = 42):
    """
    Stream through amazon-meta.txt and collect a balanced sample.
    
    Strategy:
    - First pass: Count products per group to determine proportions
    - Second pass: Sample with reservoir sampling per group/tier
    """
    random.seed(seed)
    
    # Determine if gzipped
    if filepath.endswith('.gz'):
        open_func = lambda f: gzip.open(f, 'rt', encoding='utf-8', errors='ignore')
    else:
        open_func = lambda f: open(f, 'r', encoding='utf-8', errors='ignore')
    
    logger.info("Pass 1: Counting products per group...")
    group_counts = defaultdict(int)
    total_products = 0
    
    with open_func(filepath) as f:
        current_group = None
        for line in f:
            line = line.strip()
            if line.startswith('group:'):
                current_group = line.split(':', 1)[1].strip()
                if current_group:
                    group_counts[current_group] += 1
                    total_products += 1
            if total_products % 100000 == 0 and total_products > 0:
                logger.info(f"  Scanned {total_products} products...")
    
    logger.info(f"Total products found: {total_products}")
    for g, c in sorted(group_counts.items(), key=lambda x: -x[1]):
        logger.info(f"  {g}: {c} ({100*c/total_products:.1f}%)")
    
    # Calculate targets per group (proportional)
    group_targets = {}
    for g, c in group_counts.items():
        group_targets[g] = max(1, int(target_products * c / total_products))
    
    # Adjust to hit exact target
    total_target = sum(group_targets.values())
    if total_target < target_products:
        # Add extras to largest groups
        for g in sorted(group_counts.keys(), key=lambda x: -group_counts[x]):
            if total_target >= target_products:
                break
            group_targets[g] += 1
            total_target += 1
    
    logger.info(f"\nTargets per group:")
    for g, t in sorted(group_targets.items(), key=lambda x: -x[1]):
        logger.info(f"  {g}: {t}")
    
    logger.info("\nPass 2: Collecting sampled products...")
    
    # Reservoir sampling per group with popularity stratification
    # We'll collect more than needed, then filter by popularity
    oversample_factor = 3  # Collect 3x to allow popularity filtering
    
    reservoirs = {g: [] for g in group_counts.keys()}
    reservoir_targets = {g: t * oversample_factor for g, t in group_targets.items()}
    
    products = {}
    current_product = {}
    product_count = 0
    
    with open_func(filepath) as f:
        for line in f:
            line = line.strip()
            
            if line.startswith('Id:'):
                # Save previous product
                if current_product and 'asin' in current_product:
                    group = current_product.get('group', 'Other') or 'Other'
                    if group in reservoirs:
                        target = reservoir_targets.get(group, 0)
                        reservoir = reservoirs[group]
                        
                        # Reservoir sampling
                        if len(reservoir) < target:
                            reservoir.append(current_product.copy())
                        else:
                            # Replace with decreasing probability
                            j = random.randint(0, product_count)
                            if j < target:
                                reservoir[j] = current_product.copy()
                    
                    product_count += 1
                    if product_count % 100000 == 0:
                        logger.info(f"  Processed {product_count} products...")
                
                current_product = {'id': line.split(':', 1)[1].strip()}
                
            elif line.startswith('ASIN:'):
                current_product['asin'] = line.split(':', 1)[1].strip()
            elif line.startswith('title:'):
                current_product['title'] = line.split(':', 1)[1].strip()
            elif line.startswith('group:'):
                current_product['group'] = line.split(':', 1)[1].strip()
            elif line.startswith('salesrank:'):
                try:
                    current_product['salesrank'] = int(line.split(':', 1)[1].strip())
                except:
                    current_product['salesrank'] = -1
            elif line.startswith('similar:'):
                parts = line.split()
                if len(parts) > 2:
                    current_product['similar'] = parts[2:]  # Skip "similar:" and count
            elif line.startswith('categories:'):
                current_product['categories'] = []
            elif line.startswith('|'):
                # Category path
                if 'categories' in current_product:
                    current_product['categories'].append(line)
            elif line.startswith('reviews:'):
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == 'total:' and i + 1 < len(parts):
                        try:
                            current_product['review_count'] = int(parts[i + 1])
                        except:
                            pass
                    if p == 'avg' and i + 2 < len(parts):
                        try:
                            current_product['avg_rating'] = float(parts[i + 2])
                        except:
                            pass
                current_product['reviews'] = []
            elif 'cutomer:' in line:  # Note: typo in original data
                # Parse review line
                parts = line.split()
                review = {}
                for i, p in enumerate(parts):
                    if p == 'cutomer:' and i + 1 < len(parts):
                        review['customer'] = parts[i + 1]
                    elif p == 'rating:' and i + 1 < len(parts):
                        try:
                            review['rating'] = int(parts[i + 1])
                        except:
                            pass
                    elif p == 'votes:' and i + 1 < len(parts):
                        try:
                            review['votes'] = int(parts[i + 1])
                        except:
                            pass
                    elif p == 'helpful:' and i + 1 < len(parts):
                        try:
                            review['helpful'] = int(parts[i + 1])
                        except:
                            pass
                if len(parts) > 0 and '-' in parts[0]:
                    review['date'] = parts[0]
                if 'reviews' in current_product and review.get('customer'):
                    current_product['reviews'].append(review)
        
        # Don't forget last product
        if current_product and 'asin' in current_product:
            group = current_product.get('group', 'Other') or 'Other'
            if group in reservoirs and len(reservoirs[group]) < reservoir_targets.get(group, 0):
                reservoirs[group].append(current_product.copy())
    
    logger.info(f"Collected {sum(len(r) for r in reservoirs.values())} candidate products")
    
    # Now stratify by popularity and select final sample
    logger.info("\nStratifying by popularity...")
    final_products = []
    
    for group, reservoir in reservoirs.items():
        target = group_targets[group]
        
        # Split by popularity tier
        popular = [p for p in reservoir if 0 < p.get('salesrank', -1) < 50000]
        mid = [p for p in reservoir if 50000 <= p.get('salesrank', -1) < 200000]
        tail = [p for p in reservoir if p.get('salesrank', -1) < 0 or p.get('salesrank', -1) >= 200000]
        
        # Target: 40% popular, 30% mid, 30% tail
        tier_targets = {
            'popular': int(target * 0.4),
            'mid': int(target * 0.3),
            'tail': int(target * 0.3)
        }
        
        # Prioritize products with reviews
        for tier_name, tier_list, tier_target in [
            ('popular', popular, tier_targets['popular']),
            ('mid', mid, tier_targets['mid']),
            ('tail', tail, tier_targets['tail'])
        ]:
            # Sort by review count (higher = better)
            tier_list.sort(key=lambda p: -p.get('review_count', 0))
            selected = tier_list[:tier_target]
            final_products.extend(selected)
        
        logger.info(f"  {group}: {len([p for p in final_products if p.get('group') == group])} products")
    
    # Trim to exact target
    if len(final_products) > target_products:
        random.shuffle(final_products)
        final_products = final_products[:target_products]
    
    logger.info(f"\nFinal sample: {len(final_products)} products")
    
    return final_products


def export_sample_kg(products: List[dict], output_dir: Path):
    """Export the sampled products to CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Build lookup structures
    product_by_asin = {p['asin']: p for p in products}
    sampled_asins = set(product_by_asin.keys())
    
    # 1. Products
    logger.info("Exporting products.csv...")
    with open(output_dir / 'products.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'asin', 'title', 'group', 'salesrank', 'avg_rating', 'review_count'])
        for p in products:
            writer.writerow([
                p.get('id', ''),
                p.get('asin', ''),
                p.get('title', ''),
                p.get('group', ''),
                p.get('salesrank', '') if p.get('salesrank', -1) >= 0 else '',
                p.get('avg_rating', ''),
                p.get('review_count', 0)
            ])
    logger.info(f"  {len(products)} products")
    
    # 2. Categories
    logger.info("Exporting categories.csv and in_category.csv...")
    categories = {}  # id -> {name, level, path}
    in_category_edges = []
    parent_edges = set()
    
    for p in products:
        asin = p.get('asin')
        for cat_path in p.get('categories', []):
            # Parse: |Books[283155]|Subjects[1000]|...
            parts = cat_path.split('|')
            parent_id = None
            for i, part in enumerate(parts):
                if not part or '[' not in part:
                    continue
                name = part[:part.index('[')]
                cat_id = part[part.index('[') + 1:part.index(']')]
                
                if cat_id not in categories:
                    categories[cat_id] = {
                        'id': cat_id,
                        'name': name,
                        'level': i,
                        'path': '|'.join(parts[:i + 1])
                    }
                
                # Parent relationship
                if parent_id:
                    parent_edges.add((cat_id, parent_id))
                parent_id = cat_id
            
            # Product -> leaf category
            if parent_id:
                in_category_edges.append((asin, parent_id))
    
    with open(output_dir / 'categories.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'name', 'level', 'path'])
        for cat in categories.values():
            writer.writerow([cat['id'], cat['name'], cat['level'], cat['path']])
    logger.info(f"  {len(categories)} categories")
    
    with open(output_dir / 'in_category.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['product_asin', 'category_id'])
        for asin, cat_id in in_category_edges:
            writer.writerow([asin, cat_id])
    logger.info(f"  {len(in_category_edges)} IN_CATEGORY edges")
    
    with open(output_dir / 'parent_category.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['child_id', 'parent_id'])
        for child, parent in parent_edges:
            writer.writerow([child, parent])
    logger.info(f"  {len(parent_edges)} PARENT_CATEGORY edges")
    
    # 3. Similar edges (only within sample)
    logger.info("Exporting similar.csv...")
    similar_count = 0
    with open(output_dir / 'similar.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['source_asin', 'target_asin'])
        for p in products:
            src = p.get('asin')
            for tgt in p.get('similar', []):
                if tgt in sampled_asins:
                    writer.writerow([src, tgt])
                    similar_count += 1
    logger.info(f"  {similar_count} SIMILAR edges")
    
    # 4. Reviews and customers
    logger.info("Exporting reviews.csv and customers.csv...")
    customers = set()
    review_count = 0
    with open(output_dir / 'reviews.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['customer_id', 'product_asin', 'rating', 'date', 'votes', 'helpful'])
        for p in products:
            asin = p.get('asin')
            for r in p.get('reviews', []):
                cust = r.get('customer', '')
                if cust:
                    customers.add(cust)
                    writer.writerow([
                        cust, asin,
                        r.get('rating', ''),
                        r.get('date', ''),
                        r.get('votes', 0),
                        r.get('helpful', 0)
                    ])
                    review_count += 1
    logger.info(f"  {review_count} reviews")
    
    with open(output_dir / 'customers.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['customer_id'])
        for cust in customers:
            writer.writerow([cust])
    logger.info(f"  {len(customers)} customers")
    
    # 5. Generate VAGUE edges
    logger.info("\nGenerating vague edges...")
    
    # Product categories lookup
    product_cats = defaultdict(set)
    for asin, cat_id in in_category_edges:
        product_cats[asin].add(cat_id)
    
    # POPULAR_IN
    logger.info("  POPULAR_IN...")
    popular_count = 0
    with open(output_dir / 'popular_in.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['product_asin', 'category_id', 'rank_threshold'])
        for p in products:
            rank = p.get('salesrank', -1)
            if 0 < rank < 100000:
                for cat_id in product_cats[p['asin']]:
                    writer.writerow([p['asin'], cat_id, 100000])
                    popular_count += 1
    logger.info(f"    {popular_count} edges")
    
    # RECOMMENDED_WITH (similar + both high-rated + same group)
    logger.info("  RECOMMENDED_WITH...")
    rec_count = 0
    seen = set()
    with open(output_dir / 'recommended_with.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['source_asin', 'target_asin'])
        for p in products:
            src = p['asin']
            p1_rating = p.get('avg_rating', 0)
            p1_group = p.get('group', '')
            for tgt in p.get('similar', []):
                if tgt in product_by_asin:
                    p2 = product_by_asin[tgt]
                    p2_rating = p2.get('avg_rating', 0)
                    if (p1_rating >= 4.0 and p2_rating >= 4.0 and 
                        p1_group == p2.get('group', '') and p1_group):
                        key = tuple(sorted([src, tgt]))
                        if key not in seen:
                            seen.add(key)
                            writer.writerow([src, tgt])
                            rec_count += 1
    logger.info(f"    {rec_count} edges")
    
    # INFLUENCES (customers who reviewed same products with helpful votes)
    logger.info("  INFLUENCES...")
    product_reviewers = defaultdict(list)
    for p in products:
        asin = p['asin']
        for r in p.get('reviews', []):
            votes = r.get('votes', 0)
            helpful = r.get('helpful', 0)
            if votes > 0:
                ratio = helpful / votes
                product_reviewers[asin].append((r.get('customer'), ratio))
    
    inf_count = 0
    seen = set()
    with open(output_dir / 'influences.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['source_customer', 'target_customer', 'strength'])
        for asin, reviewers in product_reviewers.items():
            if len(reviewers) < 2:
                continue
            reviewers.sort(key=lambda x: -x[1])
            for i, (influencer, ratio) in enumerate(reviewers[:2]):
                if ratio < 0.5 or not influencer:
                    continue
                for j, (target, _) in enumerate(reviewers):
                    if i != j and target:
                        key = (influencer, target)
                        if key not in seen:
                            seen.add(key)
                            writer.writerow([influencer, target, round(ratio, 2)])
                            inf_count += 1
                            if inf_count >= 50000:
                                break
                if inf_count >= 50000:
                    break
            if inf_count >= 50000:
                break
    logger.info(f"    {inf_count} edges")
    
    # RELATED_TO (products in same category)
    logger.info("  RELATED_TO...")
    cat_products = defaultdict(list)
    for asin, cats in product_cats.items():
        for cat in cats:
            cat_products[cat].append(asin)
    
    related_count = 0
    seen = set()
    with open(output_dir / 'related_to.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['source_asin', 'target_asin', 'relation_type'])
        for cat, prods in cat_products.items():
            if len(prods) < 2:
                continue
            # Sample pairs from same category
            for i, p1 in enumerate(prods[:50]):  # Limit per category
                for p2 in prods[i + 1:i + 3]:  # Max 2 relations per product per category
                    key = tuple(sorted([p1, p2]))
                    if key not in seen:
                        seen.add(key)
                        writer.writerow([p1, p2, 'same_category'])
                        related_count += 1
                        if related_count >= 100000:
                            break
                if related_count >= 100000:
                    break
            if related_count >= 100000:
                break
    logger.info(f"    {related_count} edges")
    
    return {
        'products': len(products),
        'categories': len(categories),
        'customers': len(customers),
        'reviews': review_count,
        'similar': similar_count,
        'in_category': len(in_category_edges),
        'popular_in': popular_count,
        'recommended_with': rec_count,
        'influences': inf_count,
        'related_to': related_count
    }


def main():
    parser = argparse.ArgumentParser(description="Build balanced sample KG directly from amazon-meta.txt")
    parser.add_argument('--input', '-i', type=str, default='amazon-meta.txt',
                        help='Input file (amazon-meta.txt or .txt.gz)')
    parser.add_argument('--output-dir', '-o', type=str, default='amazon_kg_sample',
                        help='Output directory for CSV files')
    parser.add_argument('--target', '-n', type=int, default=10000,
                        help='Target number of products')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    input_file = script_dir / args.input
    output_dir = script_dir / args.output_dir
    
    # Check for gzipped version if plain doesn't exist
    if not input_file.exists():
        gz_file = script_dir / (args.input + '.gz')
        if gz_file.exists():
            input_file = gz_file
            logger.info(f"Using gzipped file: {input_file}")
    
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return
    
    logger.info(f"Input: {input_file}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Target: {args.target} products")
    logger.info(f"Seed: {args.seed}")
    logger.info("=" * 60)
    
    start = datetime.now()
    
    # Parse and sample
    products = parse_amazon_meta(str(input_file), args.target, args.seed)
    
    # Export
    stats = export_sample_kg(products, output_dir)
    
    elapsed = datetime.now() - start
    
    logger.info("\n" + "=" * 60)
    logger.info("SAMPLE KG COMPLETE!")
    logger.info("=" * 60)
    logger.info(f"Time: {elapsed}")
    logger.info(f"\nStatistics:")
    for k, v in stats.items():
        logger.info(f"  {k}: {v:,}")
    logger.info(f"\nOutput: {output_dir}")
    logger.info("\nFiles:")
    for f in sorted(output_dir.glob('*.csv')):
        size_kb = f.stat().st_size / 1024
        logger.info(f"  {f.name}: {size_kb:.1f} KB")


if __name__ == '__main__':
    main()

