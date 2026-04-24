#!/usr/bin/env python3
"""
Prepare Text2Cypher SFT data from queries_with_nl_final.json
Converts to parquet format with messages for AgentSFTTrainer
"""
import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Load schema for system prompt
def load_minimal_schema():
    """Load minimal schema from the text2cypher agent"""
    schema_path = Path(__file__).parent / "PankBaseAgent/text_to_cypher/data/input/neo4j_schema.json"
    
    with open(schema_path) as f:
        full_schema = json.load(f)
    
    # Create minimal schema string
    node_types = full_schema.get("node_types", {})
    edge_types = full_schema.get("edge_types", {})
    
    # Extract node labels with key properties
    nodes_info = []
    for label, spec in node_types.items():
        short_label = label.split(";")[-1]
        props = list(spec.get("properties", {}).keys())[:5]  # Top 5 properties
        nodes_info.append(f"  {short_label}: {', '.join(props)}")
    
    # Extract relationship types
    rels_info = []
    for rel, spec in edge_types.items():
        short_rel = rel.split(";")[-1]
        source = spec.get("source_node_type", "").split(";")[-1]
        target = spec.get("target_node_type", "").split(";")[-1]
        rels_info.append(f"  {short_rel}: {source} -> {target}")
    
    schema_str = "Node Types:\n" + "\n".join(nodes_info[:15])  # Top 15 node types
    schema_str += "\n\nRelationship Types:\n" + "\n".join(rels_info[:20])  # Top 20 relationships
    
    return schema_str


def prepare_text2cypher_data():
    """Convert queries_with_nl_final.json to SFT format"""
    
    # Load the queries
    data_path = Path(__file__).parent / "queries_with_nl_final.json"
    print(f"Loading data from {data_path}")
    
    with open(data_path) as f:
        queries = json.load(f)
    
    print(f"Loaded {len(queries)} query examples")
    
    # Load schema
    schema = load_minimal_schema()
    
    # System prompt for Text2Cypher
    system_prompt = f"""Generate Cypher statement to query a biomedical graph database.
Use only the provided relationship types and properties in the schema.

CRITICAL RULES:
1. Every relationship MUST have a variable name: WRONG: [:regulation] RIGHT: [r:regulation]
2. Always use DISTINCT in collect() statements
3. Disease name: ALWAYS use 'type 1 diabetes' (lowercase, never T1D)
4. Name ALL variables in MATCH clause
5. Use WHERE constraints to filter results (by name, id, or properties)
6. Avoid unconstrained queries that return ALL nodes

Schema:
{schema}

Output only the Cypher query, no explanations."""
    
    # Convert to messages format
    sft_examples = []
    for item in queries:
        question = item["natural_language"]
        cypher = item["query"]
        
        # Create conversation with system, user, assistant
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}"},
            {"role": "assistant", "content": cypher}
        ]
        
        sft_examples.append({"messages": messages})
    
    print(f"Created {len(sft_examples)} SFT examples")
    
    # Split into train/val (90/10)
    train_examples, val_examples = train_test_split(
        sft_examples, 
        test_size=0.1, 
        random_state=42
    )
    
    print(f"Train: {len(train_examples)}, Val: {len(val_examples)}")
    
    # Convert to DataFrame and save as parquet
    train_df = pd.DataFrame(train_examples)
    val_df = pd.DataFrame(val_examples)
    
    output_dir = Path(__file__).parent / "sft_data"
    output_dir.mkdir(exist_ok=True)
    
    train_path = output_dir / "text2cypher_train.parquet"
    val_path = output_dir / "text2cypher_val.parquet"
    
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    
    print(f"\nSaved training data to: {train_path}")
    print(f"Saved validation data to: {val_path}")
    
    # Print example
    print("\n" + "="*80)
    print("EXAMPLE SFT ENTRY:")
    print("="*80)
    example = train_examples[0]
    for msg in example["messages"]:
        print(f"\n[{msg['role'].upper()}]")
        content = msg['content']
        if len(content) > 500:
            print(content[:500] + "...")
        else:
            print(content)
    
    return train_path, val_path


if __name__ == "__main__":
    train_path, val_path = prepare_text2cypher_data()
    print("\n✅ Data preparation complete!")
    print(f"   Train: {train_path}")
    print(f"   Val: {val_path}")

