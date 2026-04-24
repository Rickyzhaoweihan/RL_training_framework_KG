# Collaborative Multi-Agent Text2Cypher RL Training - Implementation Plan

## Executive Summary

**Goal**: Train two collaborative agents to answer biomedical questions using a knowledge graph (Pankbase).

**Agents**:
1. **Cypher Generator**: Navigates KG by generating multi-step Cypher queries
2. **Orchestrator**: Generates training questions, evaluates data quality, synthesizes answers

**Framework**: Uses `rllm` framework for RL training (PPO)

**Training Stages**: Easy → Medium → Hard (curriculum learning based on trajectory length/subgraph complexity)

**Key Insight**: Orchestrator evaluates BOTH data quality AND answer quality. No external judge.

---

## System Architecture

```
Training Loop:
     ↓
Orchestrator (Question Generator) → Generates training question (within scope)
     ↓
Cypher Generator (Multi-Step) → Executes 1-5 Cypher queries against Neo4j
     ↓
Orchestrator (Data Quality Evaluator) → Evaluates retrieved data quality & trajectory
     ↓
Orchestrator (Answer Synthesizer) → Combines retrieved data into answer
     ↓
Orchestrator (Answer Evaluator) → Evaluates final answer quality
     ↓
Rewards → Both agents trained with PPO
     ↓
Experience Buffer → Learns patterns (fast queries, high-yield, bad data regions)
```

---

## Phase 0: Setup ✅ COMPLETED

### Data
- **Source**: `queries_with_nl_final.json` (6,002 question-Cypher pairs)
- **Processed**: `sft_data/text2cypher_train.parquet`, `text2cypher_val.parquet`

### Models
- **Cypher Generator**: `qwen2.5-coder-14b/` (SFT trained)
- **Orchestrator**: `qwen2.5-14b/` (base model)

### SFT Training ✅
- Cypher Generator trained for 3 epochs
- Output: `outputs/text2cypher_sft/checkpoint_epoch_3/`
- Performance: 85-90% syntax accuracy

---

## Phase 1: Agent Implementation

### 1.1 Cypher Generator Agent

**File**: `agents/cypher_generator_agent.py`

**Purpose**: Multi-step KG navigator that generates Cypher queries

**State Space** (included in prompt):
- Question (original NL question)
- Query history (previous Cypher queries)
- Result history (execution results with timing)
- Current step (1-5)
- Learned rules (from experience buffer, including bad data regions to avoid)

**Action Space**: Cypher query strings OR "DONE" signal

---

#### Cypher Generator Prompt Design

**Token Budget: ~2450 tokens** (for 14B model with 3072 context limit)

```
[System Rules - 200 tokens] EXPLICIT
- Cypher syntax: relationships MUST have variables [r:type] not [:type]
- WHERE clause REQUIRED for filtering (never return ALL nodes)
- Return format: WITH collect(DISTINCT ...) AS nodes, collect(DISTINCT ...) AS edges RETURN nodes, edges;
- Output DONE when sufficient data retrieved
- Performance rules: prefer specific filters, use LIMIT, avoid cartesian products

[Learned Rules - 200 tokens] FROM EXPERIENCE (INCREASED)
- Top 3 good patterns: Fast queries, high-yield, optimal stopping
- Top 2 warnings: Bad data regions, semantic ambiguities (NEW)
  * Semantic ambiguities: Edge definitions that differ from common understanding
  * Example: "⚠️ [:regulates] includes indirect associations. For 'direct' questions, filter by evidence_type"

[Schema - 600 tokens] FILTERED (REDUCED from 800)
- Only node/edge types relevant to question
- Key properties only (id, name, chr, etc.)
- Relationship directions

[History - 1200 tokens] COMPRESSED (REDUCED from 1400)
- Last 2 steps: full detail with data quality feedback
- Older steps: summarized
- Execution time: ⚡(<100ms) ○(<500ms) △(<1000ms) ✗(>1000ms)
- Data quality: ✓(good) ○(ok) ✗(poor) - NEW
- Semantic warnings: ⚠️ if ambiguous edge used - NEW

[Question + Instruction - 250 tokens]
- Original question
- Current step instruction
- Scope reminder (stay within relevant node/edge types)
```

**Example Prompt (Step 2)**:
```
You are a Cypher query generator for a biomedical knowledge graph.

CRITICAL RULES:
1. Every relationship MUST have a variable: [r:type] not [:type]
2. Always use WHERE clause to filter
3. Return format: WITH collect(...) AS nodes/edges
4. Output DONE when sufficient data retrieved

LEARNED PATTERNS:
1. For gene queries: Use MATCH + WHERE filter (fast: 150ms, high quality)
2. For interaction queries: Pattern returns many results efficiently

WARNINGS - SEMANTIC AMBIGUITIES (discovered through experience):
⚠️ [:regulates]: Includes indirect associations, not just direct regulation. 
   For "direct" questions, add filter: WHERE r.evidence_type = 'direct transcription'
   Confidence: 0.9
⚠️ [:associated_with]: Very broad, mixes causal and correlational relationships.
   For causal questions, avoid this edge or filter by r.association_type
   Confidence: 0.8

SCHEMA (relevant parts):
Node types:
  - gene: id, name, chr, start_loc, end_loc
  - snp: id, chr, start_loc, ref, alt
Relationships:
  - physical_interaction: gene -> gene
  - part_of_QTL_signal: snp -> gene
  - regulates: gene -> gene (⚠️ see warnings above)

QUESTION: What genes directly regulate INS expression?

PREVIOUS EXPLORATION:
Step 1:
  Query: MATCH (g1:gene)-[r:regulates]->(g2:gene) WHERE g2.name = 'INS' WITH collect(DISTINCT g1) AS nodes, collect(DISTINCT r) AS edges RETURN nodes, edges;
  Results: 47 genes ○ (180ms)
  Data Quality: ✗ (low - semantic ambiguity detected)
  Warning: ⚠️ [:regulates] used - includes indirect associations

Step 2: Refine query to address semantic ambiguity or output DONE:
```

---

#### Cypher Generator Reward Function

**File**: `rewards/cypher_reward.py`

**Reward Formula**:
```python
def cypher_generator_reward_fn(task_info: dict, action: str) -> RewardOutput:
    """
    Reward for Cypher Generator
    
    Args:
        task_info: {
            'question': str,
            'cypher_trajectory': list[dict],  # query, result, success, execution_time_ms, num_results
            'answer_quality_score': float,    # FROM ORCHESTRATOR (answer evaluation)
            'data_quality_score': float,      # FROM ORCHESTRATOR (data evaluation) - NEW
            'trajectory_quality_score': float, # FROM ORCHESTRATOR (trajectory evaluation) - NEW
            'num_steps': int
        }
    """
    
    answer_quality = task_info.get('answer_quality_score', 0.5)
    data_quality = task_info.get('data_quality_score', 0.5)  # NEW
    trajectory_quality = task_info.get('trajectory_quality_score', 0.5)  # NEW
    cypher_trajectory = task_info.get('cypher_trajectory', [])
    
    # Component 1: Answer quality (25%) - Final answer from Orchestrator
    # Component 2: Data quality (25%) - Data relevance/completeness from Orchestrator - NEW
    # Component 3: Trajectory quality (20%) - Search strategy from Orchestrator - NEW
    
    # Component 4: Cypher correctness (15%)
    cypher_scores = []
    for step in cypher_trajectory:
        if not step.get('success', False):
            cypher_scores.append(0.0)
        elif not step.get('has_data', False):
            cypher_scores.append(0.3)
        else:
            # Syntax validation + execution success
            syntax_score = validate_cypher(step['query'])['score'] / 100.0
            cypher_scores.append(0.6 * syntax_score + 0.4 * 1.0)
    
    avg_cypher_score = np.mean(cypher_scores) if cypher_scores else 0.0
    
    # Component 5: Retrieval efficiency (10%)
    total_results = sum(step.get('num_results', 0) for step in cypher_trajectory)
    num_steps = len(cypher_trajectory)
    efficiency_score = min(1.0, total_results / (num_steps * 10))
    
    # Component 6: Execution time (10%)
    total_time = sum(step.get('execution_time_ms', 0) for step in cypher_trajectory)
    avg_time = total_time / max(num_steps, 1)
    time_score = np.exp(-avg_time / 1000.0)
    time_score = max(0.2, min(1.0, time_score))
    
    # Penalties
    step_penalty = max(0.0, (num_steps - 3) * 0.05)
    
    if num_steps < 2 and total_results < 5:
        stopping_penalty = 0.2  # Stopped too early
    elif num_steps >= 5 and cypher_scores[-1] < 0.3:
        stopping_penalty = 0.1  # Should have stopped earlier
    else:
        stopping_penalty = 0.0
    
    # NEW: Data quality penalty for retrieving bad data or using ambiguous edges
    data_quality_penalty = 0.0
    semantic_ambiguity_penalty = 0.0
    
    if data_quality < 0.4:
        data_quality_penalty = 0.1  # Penalty for low-quality data retrieval
    
    # Additional penalty if semantic ambiguity was detected
    doubt_level = episode_data.get('doubt_level', 0.0)
    if doubt_level > 0.6:
        # Penalize for using semantically ambiguous edges
        semantic_ambiguity_penalty = 0.05 * doubt_level  # Up to 0.05 penalty
    
    # Final reward
    reward = (
        0.25 * answer_quality +        # Final answer quality
        0.25 * data_quality +          # Data quality - NEW
        0.20 * trajectory_quality +    # Trajectory quality - NEW
        0.15 * avg_cypher_score +      # Cypher correctness
        0.10 * efficiency_score +      # Retrieval efficiency
        0.10 * time_score -            # Execution time
        step_penalty -
        stopping_penalty -
        data_quality_penalty -         # NEW
        semantic_ambiguity_penalty     # NEW: Penalty for using ambiguous edges
    )
    
    reward = max(0.0, min(1.0, reward))
    
    return RewardOutput(
        reward=reward,
        metadata={
            'answer_quality': answer_quality,
            'data_quality': data_quality,           # NEW
            'trajectory_quality': trajectory_quality, # NEW
            'cypher_correctness': avg_cypher_score,
            'efficiency': efficiency_score,
            'time_score': time_score,
            'avg_execution_time_ms': avg_time,
            'num_steps': num_steps,
            'data_quality_penalty': data_quality_penalty,  # NEW
            'semantic_ambiguity_penalty': semantic_ambiguity_penalty,  # NEW
            'doubt_level': doubt_level  # NEW
        },
        is_correct=(answer_quality > 0.7 and data_quality > 0.6)
    )
```

**Reward Breakdown**:
- **25%** Answer quality (from Orchestrator answer evaluation)
- **25%** Data quality (from Orchestrator data evaluation) - **NEW**
- **20%** Trajectory quality (from Orchestrator trajectory evaluation) - **NEW**
- **15%** Cypher correctness (syntax + execution)
- **10%** Retrieval efficiency (data per step)
- **10%** Execution time (speed)

**What's in this reward** (IMPLICIT RULES):
- ✅ Answer quality preference
- ✅ Data quality preference (avoid bad/confusing data)
- ✅ Trajectory quality preference (effective search strategy)
- ✅ Syntax correctness
- ✅ Execution success
- ✅ Query speed
- ✅ Data retrieval efficiency

---

### 1.2 Orchestrator Agent

**File**: `agents/orchestrator_agent.py`

**Purpose**: Four-role coordinator (added data quality evaluation)

---

#### Role 1: Question Generator (Training Time)

**Purpose**: Generate training questions within scope to guide Cypher Generator's learning

**State** (included in prompt):
- Schema (filtered, relevant parts only)
- Difficulty level (easy/medium/hard)
- Curriculum constraints (max_hops, focus_area)
- Scope constraints (allowed node/edge types)
- Problematic regions (from experience buffer)
- Recent questions (for diversity)

**Prompt Design** (Token Budget: ~1800 tokens):

```
[Schema Summary - 400 tokens] FILTERED & REDUCED
- Only core node/edge types
- Key properties only

[Curriculum Constraints - 100 tokens]
- Difficulty: easy/medium/hard
- Max hops: 2/3/5
- Focus area: specific domain if any

[Scope Constraints - 200 tokens] NEW
- Allowed node types: [list]
- Allowed edge types: [list]
- Avoid regions: [problematic node/edge combinations from experience]

[Recent Questions - 600 tokens]
- Last 20 questions for diversity check

[Task Instruction - 500 tokens]
- Generate answerable question WITHIN SCOPE
- Requirements per difficulty level
```

**Example Prompt**:
```
You are a question generator for a biomedical knowledge graph.

SCHEMA (core types):
Nodes: gene, snp, disease, cell_type, protein
Edges: physical_interaction, part_of_QTL_signal, expressed_in, associated_with

CURRICULUM:
Difficulty: medium
Max hops: 3
Focus: gene interactions and expression

SCOPE CONSTRAINTS:
✓ Allowed: gene, snp, protein nodes; physical_interaction, expressed_in edges
✗ Avoid: [gene]-[:has_variant]->[variant] (returns inconsistent data)
✗ Avoid: [disease]-[:associated_with]->[gene] for expression questions (confusing)

RECENT QUESTIONS (for diversity):
1. What genes interact with INS?
2. Find SNPs in the PARK2 gene region
...

TASK: Generate ONE question that:
- Is answerable using allowed node/edge types
- Matches medium difficulty (2-3 hops, multiple filters)
- Is different from recent questions
- Stays within scope constraints

Generate question:
```

**Reward** (Total = 1.0):
```python
reward = (
    0.40 * question_answerability +  # Did Cypher Generator succeed?
    0.30 * difficulty_appropriate +  # Success rate ~60% (challenging but achievable)
    0.20 * diversity_score +         # Different from recent questions
    0.10 * scope_adherence          # Stayed within scope - NEW
)
```

---

#### Role 2: Data Quality Evaluator (NEW - Always, BEFORE synthesis)

**Purpose**: Evaluate quality of retrieved data, trajectory effectiveness, AND identify semantic ambiguities in KG schema

**State** (included in prompt):
- Question
- Cypher trajectory (all queries executed)
- Retrieved data summaries
- Execution times
- Known semantic issues (from experience buffer)

**Prompt Design** (Token Budget: ~2200 tokens):

```
[Question - 100 tokens]
[Cypher Trajectory - 1400 tokens]
- Each step: query, data summary, execution time, num_results
[Known Semantic Issues - 200 tokens] NEW
- Previously identified edge/node definition ambiguities
[Evaluation Criteria - 500 tokens]
```

**Example Prompt**:
```
You are a data quality evaluator for knowledge graph retrieval.

QUESTION: What genes directly regulate INS expression?

RETRIEVED DATA TRAJECTORY:
Step 1:
  Query: MATCH (g1:gene)-[r:regulates]->(g2:gene) WHERE g2.name = 'INS' WITH collect(DISTINCT g1) AS nodes, collect(DISTINCT r) AS edges RETURN nodes, edges;
  Execution: 180ms
  Results: 47 genes (TP53, MYC, FOXO1, PPARG, ...)
  Data: Gene names, IDs, relationship properties

Step 2:
  Query: MATCH (g:gene)-[r:regulates]->(target:gene {name: 'INS'}) RETURN g.name, r.evidence_type, r.confidence
  Execution: 220ms
  Results: Same 47 genes with evidence types
  Evidence types: "co-expression", "protein-protein interaction", "pathway membership", "direct transcription"
  Confidence scores: 0.3-0.9

KNOWN SEMANTIC ISSUES (from experience):
- [gene]-[:associated_with]->[disease]: Often indirect associations, not causal (confidence: high)

EVALUATE WITH SKEPTICISM:
1. Relevance: Does this data help answer the question?
   - Question asks for "directly regulate"
   - Retrieved 47 genes via [:regulates] edge
   - BUT: Evidence types show mixed signals ⚠️
     * "direct transcription" (5 genes) - likely direct
     * "co-expression" (20 genes) - NOT direct regulation
     * "protein-protein interaction" (15 genes) - possibly indirect
     * "pathway membership" (7 genes) - likely indirect
   - Relevance: MIXED - only subset is truly direct ○

2. Completeness: Is sufficient data retrieved?
   - 47 genes total, but only ~5 are direct regulators
   - For "direct regulation" question: incomplete/noisy ○

3. Data Quality: Is the data clean/consistent/trustworthy?
   - Gene data: standard format ✓
   - BUT: Semantic issue detected ⚠️
     * [:regulates] edge appears to include BOTH direct AND indirect regulation
     * This is NOT consistent with common understanding of "regulates"
     * In typical biology: "regulates" implies direct mechanism
     * In this KG: "regulates" seems to mean "associated with regulation" (broader)

4. Semantic Ambiguity Detection:
   - Edge [:regulates] has ambiguous definition
   - Mixes direct transcriptional regulation with indirect associations
   - This will cause confusion for questions asking about "direct" relationships
   - Confidence: HIGH (evidence types clearly show mixed semantics)

5. Trajectory Quality: Was the search strategy effective?
   - Strategy was reasonable given schema
   - BUT: Agent couldn't know [:regulates] is ambiguous ○
   - Should have filtered by evidence_type="direct transcription"

6. Problematic Regions: Any bad/questionable data encountered?
   - YES: [:regulates] edge has semantic ambiguity
   - Issue: Broader definition than common understanding
   - Impact: Will mislead on questions about "direct" relationships

OUTPUT JSON:
{
    "data_quality_score": 0.4,  // Low due to semantic ambiguity
    "relevance_score": 0.5,     // Mixed - only subset relevant
    "completeness_score": 0.6,  // Has data but noisy
    "consistency_score": 0.3,   // Inconsistent with common understanding
    "trajectory_quality_score": 0.5,  // Reasonable strategy, couldn't predict ambiguity
    "reasoning": "Retrieved data contains semantic ambiguity. The [:regulates] edge includes both direct and indirect regulation, inconsistent with common biological understanding. Only ~5/47 genes are direct regulators based on evidence types.",
    "semantic_issues": [
        {
            "edge_type": "regulates",
            "node_types": ["gene", "gene"],
            "issue": "ambiguous_definition",
            "description": "[:regulates] includes both direct transcriptional regulation and indirect associations (co-expression, pathway membership). Common understanding: 'regulates' implies direct mechanism. KG definition: broader, includes indirect.",
            "evidence": "Evidence types show 'co-expression', 'protein-protein interaction', 'pathway membership' alongside 'direct transcription'",
            "confidence": 0.9,
            "recommendation": "For 'direct regulation' questions, filter by evidence_type='direct transcription' or avoid [:regulates] edge"
        }
    ],
    "problematic_regions": [
        {
            "node_type": "gene",
            "edge_type": "regulates",
            "issue": "semantic_ambiguity",
            "severity": "high"
        }
    ],
    "could_answer_question": false,  // Cannot reliably answer "direct regulate" with this data
    "doubt_level": 0.7  // High doubt about data appropriateness
}
```

**Key Additions**:
1. **Semantic Ambiguity Detection**: Orchestrator actively looks for definition mismatches
2. **Doubt Level**: Quantifies skepticism about data appropriateness
3. **Evidence-Based Reasoning**: Uses retrieved data properties to identify ambiguities
4. **Recommendations**: Suggests how to avoid the ambiguous edge/node in future

**Output**: Scores + semantic issues that feed into:
- Cypher Generator reward (penalized for using ambiguous edges)
- Experience buffer (stores semantic issues)

---

#### Role 3: Answer Synthesizer (Always, AFTER data evaluation)

**Purpose**: Convert retrieved KG data into natural language answer

**Prompt Design** (Token Budget: ~2000 tokens):

```
[Question - 100 tokens]
[Retrieved Data - 1200 tokens]
- Formatted summaries from trajectory
[Data Quality Feedback - 200 tokens] NEW
- Relevance, completeness scores from Role 2
[Task Instruction - 500 tokens]
```

**Example Prompt**:
```
You are a biomedical answer synthesizer.

QUESTION: What genes interact with INS?

RETRIEVED DATA:
Step 1: Found 23 genes with physical interactions to INS
  - GCG (glucagon, chr 2)
  - IAPP (islet amyloid polypeptide, chr 12)
  - SST (somatostatin, chr 3)
  - ... (20 more genes)

Step 2: Found cell type expression for interacting genes
  - Beta cells, alpha cells, delta cells

DATA QUALITY ASSESSMENT:
- Relevance: High (directly answers question)
- Completeness: High (comprehensive list)
- Data Quality: High (consistent, trustworthy)

TASK: Synthesize comprehensive answer
- Format data into clear natural language
- Add biological interpretation and context
- Acknowledge limitations if data incomplete
- Cite specific numbers/entities from data
- Focus on most relevant information

Generate answer:
```

**Reward** (Total = 1.0):
```python
reward = (
    0.70 * answer_quality_score +   # From Role 4 (self-evaluation)
    0.30 * data_utilization         # How well retrieved data is used
)
```

---

#### Role 4: Answer Quality Evaluator (Always, AFTER synthesis)

**Purpose**: Evaluate final answer quality

**Prompt Design** (Token Budget: ~1500 tokens):

```
[Question - 100 tokens]
[Answer - 500 tokens]
[Evaluation Criteria - 400 tokens]
[Output Format - 500 tokens]
```

**Example Prompt**:
```
You are an answer quality evaluator.

QUESTION: What genes interact with INS?

ANSWER: Based on the knowledge graph, 23 genes have physical interactions with INS (insulin). The most notable interacting genes include GCG (glucagon), IAPP (islet amyloid polypeptide), and SST (somatostatin). These genes are primarily expressed in pancreatic islet cells (beta, alpha, and delta cells) and play important roles in glucose metabolism and hormone regulation. The complete list includes 23 genes distributed across multiple chromosomes, suggesting a complex regulatory network for insulin function.

EVALUATE objectively:
1. Correctness: Does it answer the question?
   - Yes, lists genes that interact with INS ✓

2. Completeness: Is important information included?
   - Mentions 23 genes, names key ones ✓
   - Adds biological context ✓

3. Clarity: Is it well-formatted and understandable?
   - Clear, well-structured ✓

4. Accuracy: Are facts/numbers correct based on retrieved data?
   - 23 genes matches data ✓
   - Gene names match data ✓
   - Biological interpretation reasonable ✓

OUTPUT JSON:
{
    "score": <float 0-1>,
    "correctness": <0-1>,
    "completeness": <0-1>,
    "clarity": <0-1>,
    "accuracy": <0-1>,
    "reasoning": "<brief explanation>",
    "strengths": "<what's good>",
    "weaknesses": "<what could improve>"
}
```

**Output**: Score that becomes primary reward signal for both agents

---

### 1.3 Experience Buffer

**File**: `agents/experience_buffer.py`

**Purpose**: Accumulate learned patterns from successful episodes

**Pattern Types Extracted** (from episodes with reward > 0.7):

1. **Fast Query Patterns**: execution_time < 200ms
   - Generalized query structure
   - Context keywords (gene, snp, interaction, etc.)
   - Example: "For gene queries: Use MATCH + WHERE filter (fast: 150ms)"

2. **High-Yield Patterns**: num_results > 20
   - Query structures that return many results
   - Example: "For interaction queries: Pattern returns many results efficiently"

3. **Optimal Stopping Patterns**: Good stopping decisions
   - When to output DONE based on data sufficiency
   - Example: "Stop after 2-3 steps when data sufficient for simple questions"

4. **Bad Data Regions**: data_quality_score < 0.4 - **NEW**
   - Node/edge type combinations that return confusing/low-quality data
   - Example: "Avoid [gene]-[:has_variant]->[variant] for expression questions (returns inconsistent data)"
   - Example: "Avoid [disease]-[:associated_with]->[gene] when asking about protein interactions (wrong context)"

5. **Semantic Ambiguities**: doubt_level > 0.6 - **NEW**
   - Edge/node definitions that differ from common understanding
   - Discovered through experience, not known upfront
   - Example: "[:regulates] edge includes indirect associations, not just direct regulation. For 'direct' questions, filter by evidence_type='direct transcription'"
   - Example: "[:interacts_with] edge mixes physical binding with genetic interactions. Ambiguous for protein structure questions"
   - Includes confidence score and recommendation for how to handle

**Storage**:
- Max 100 patterns (25 per type)
- Each pattern tracks: type, structure, context, frequency, avg_reward, avg_data_quality
- Removes least useful patterns when full (lowest frequency × avg_reward)

**Retrieval**:
- Context-aware: matches question keywords to pattern contexts
- Relevance score = 0.4×context_overlap + 0.3×frequency + 0.3×avg_reward
- Returns top 5 most relevant patterns (including bad regions to avoid)

**Integration**:
- **Cypher Generator**: Gets top 5 patterns (including bad regions) in prompt
- **Orchestrator (Question Gen)**: Gets bad regions as scope constraints
- Updated after each epoch with high-reward episodes

**New Methods**:

```python
def extract_bad_data_regions(self, episode_data):
    """
    Extract problematic node/edge combinations from low data quality episodes
    
    Args:
        episode_data: {
            'question': str,
            'cypher_trajectory': list,
            'data_quality_score': float,
            'problematic_regions': list[dict]  # From Orchestrator evaluation
        }
    """
    if episode_data['data_quality_score'] < 0.4:
        for region in episode_data.get('problematic_regions', []):
            pattern = {
                'type': 'bad_data_region',
                'node_type': region['node_type'],
                'edge_type': region['edge_type'],
                'issue': region['issue'],
                'context': self._extract_context(episode_data['question']),
                'description': f"Avoid {region['node_type']}-[:{region['edge_type']}] for {region['issue']}"
            }
            self._add_or_update_pattern(pattern)

def extract_semantic_ambiguities(self, episode_data):
    """
    Extract semantic ambiguities discovered by Orchestrator
    
    These are edge/node definitions that differ from common understanding.
    Cannot be known upfront - must be discovered through experience.
    
    Args:
        episode_data: {
            'question': str,
            'cypher_trajectory': list,
            'data_quality_score': float,
            'doubt_level': float,  # NEW: Orchestrator's skepticism level
            'semantic_issues': list[dict]  # NEW: From Orchestrator evaluation
        }
    """
    doubt_level = episode_data.get('doubt_level', 0.0)
    
    # High doubt indicates potential semantic ambiguity
    if doubt_level > 0.6:
        for issue in episode_data.get('semantic_issues', []):
            # Only store high-confidence semantic issues
            if issue.get('confidence', 0.0) > 0.7:
                pattern = {
                    'type': 'semantic_ambiguity',
                    'edge_type': issue['edge_type'],
                    'node_types': issue['node_types'],
                    'issue': issue['issue'],  # e.g., "ambiguous_definition"
                    'description': issue['description'],
                    'evidence': issue['evidence'],
                    'confidence': issue['confidence'],
                    'recommendation': issue['recommendation'],
                    'context': self._extract_context(episode_data['question']),
                    'frequency': 1,
                    'avg_doubt': doubt_level
                }
                
                # Update if already exists (increase confidence)
                pattern_key = f"semantic:{issue['edge_type']}:{issue['issue']}"
                if pattern_key in self.pattern_index:
                    idx = self.pattern_index[pattern_key]
                    existing = self.experiences[idx]
                    # Increase confidence with more observations
                    existing['frequency'] += 1
                    existing['confidence'] = min(1.0, existing['confidence'] + 0.05)
                    existing['avg_doubt'] = (existing['avg_doubt'] * 0.8 + doubt_level * 0.2)
                else:
                    self._add_or_update_pattern(pattern)

def get_semantic_issues_for_prompt(self, question, top_k=3):
    """
    Retrieve most relevant semantic ambiguities for prompt
    
    Returns:
        List of semantic issue descriptions for inclusion in prompt
    """
    semantic_patterns = [
        exp for exp in self.experiences 
        if exp['type'] == 'semantic_ambiguity' and exp['confidence'] > 0.7
    ]
    
    if not semantic_patterns:
        return []
    
    # Score by relevance to question
    question_context = self._extract_context(question)
    scored = []
    
    for pattern in semantic_patterns:
        context_overlap = len(set(question_context) & set(pattern['context']))
        relevance = context_overlap / max(len(question_context), 1)
        
        # Combine relevance, confidence, and frequency
        score = (
            0.4 * relevance +
            0.4 * pattern['confidence'] +
            0.2 * min(pattern['frequency'] / 5, 1.0)
        )
        
        scored.append((score, pattern))
    
    # Sort and take top_k
    scored.sort(reverse=True, key=lambda x: x[0])
    top_patterns = scored[:top_k]
    
    # Format for prompt
    issues = []
    for score, pattern in top_patterns:
        issue_text = f"⚠️ {pattern['edge_type']}: {pattern['description']} (confidence: {pattern['confidence']:.1f})\n   Recommendation: {pattern['recommendation']}"
        issues.append(issue_text)
    
    return issues
```

---

## Phase 2: Environment Implementation

### 2.1 Graph Reasoning Environment

**File**: `environments/graph_reasoning_env.py`

**Purpose**: Execute Cypher queries against Neo4j, return results

**Inherits**: `rllm.environments.base.multi_turn_env.MultiTurnEnvironment`

**Key Methods**:
- `reset()`: Initialize episode with question
- `step(action)`: Execute Cypher, return (obs, reward, done, info)
- `get_reward_and_next_obs()`: Required by MultiTurnEnvironment
- `from_dict()`: Factory method for rllm

**Execution**:
- API: Pankbase Neo4j endpoint (AWS Lambda)
- Tracks: execution_time_ms, num_results, success, has_data
- Stores trajectory in task dict for reward function

**Observation Format**:
```python
{
    'question': str,
    'previous_query': str,
    'previous_result': {
        'success': bool,
        'has_data': bool,
        'result': dict,
        'num_results': int,
        'execution_time_ms': float,
        'data_summary': str  # NEW: Brief summary for prompt
    },
    'turn': int,
    'history': {
        'queries': list,
        'results': list
    }
}
```

---

## Phase 3: Reward Functions Summary

### 3.1 Reward Design Overview

**Key Principle**: Orchestrator evaluates BOTH data quality AND answer quality. Both feed into agent rewards.

| Component | Cypher Generator | Orchestrator (Synth) | Orchestrator (Gen) |
|-----------|------------------|----------------------|--------------------|
| **Answer Quality** | 25% | 70% | - |
| **Data Quality** | 25% (NEW) | - | - |
| **Trajectory Quality** | 20% (NEW) | - | - |
| **Agent Skill** | 15% (correctness) | - | 30% (difficulty) |
| **Efficiency** | 10% (retrieval) | 30% (data use) | 20% (diversity) |
| **Speed** | 10% (exec time) | - | - |
| **Scope** | - | - | 10% (adherence) |
| **Answerability** | - | - | 40% |

**Critical Insights**: 
- NO external judge
- Orchestrator evaluates data quality BEFORE synthesizing answer
- Orchestrator evaluates answer quality AFTER synthesizing answer
- Cypher Generator gets rewards from BOTH evaluations
- Experience buffer learns bad data regions to avoid

---

## Phase 4: Training Orchestration

### 4.0 Training Stability Strategy (Mitigating Circular Dependencies)

**Problem**: Circular dependency risk where Orchestrator evaluates data quality → feeds into Cypher reward → updates Cypher Generator → changes data retrieval → Orchestrator sees different data → might change evaluation standards.

**Solution**: Multi-pronged approach combining EMA evaluation, asymmetric update frequencies, and phased training.

#### Strategy 1: EMA Evaluator (Primary Solution)

Maintain two versions of the Orchestrator:
- **Trainable Orchestrator**: Updated via PPO (Roles 1 & 3: Question Gen, Answer Synthesis)
- **EMA Evaluator**: Slow-moving version for stable evaluation (Roles 2 & 4: Data Quality Eval, Answer Quality Eval)

```python
# Initialize once at training start
orchestrator_train = OrchestratorAgent()      # Updated via PPO
orchestrator_eval = copy.deepcopy(orchestrator_train)  # EMA version

# After each Orchestrator update
ema_decay = 0.99  # Slow updates
for param_train, param_eval in zip(orchestrator_train.parameters(), 
                                     orchestrator_eval.parameters()):
    param_eval.data = ema_decay * param_eval.data + (1 - ema_decay) * param_train.data
```

**Why this works**:
- Evaluation changes slowly and smoothly (no sudden reward shifts)
- Trainable version can adapt to improve question generation and synthesis
- Similar to target networks in TD3/SAC

#### Strategy 2: Asymmetric Update Frequencies

Update agents at different rates based on task complexity:

| Agent | Update Frequency | Reasoning |
|-------|------------------|-----------|
| Cypher Generator | Every epoch | Complex task, needs frequent updates |
| Orchestrator (Gen/Synth) | Every 3 epochs | Simpler task, less frequent updates |
| Orchestrator (Eval) | EMA only | Stable evaluation needed |

#### Strategy 3: Phased Training Schedule

Progressive co-adaptation across three phases:

**Phase 1: Warm-up (Epochs 1-5)**
- Freeze Orchestrator completely
- Only train Cypher Generator
- Let it learn basic query patterns without moving target
- Use base Orchestrator for all evaluations

**Phase 2: Alternating Updates (Epochs 6-20)**
- Update Cypher Generator every epoch
- Update Orchestrator every 3 epochs
- Use EMA version for all evaluations
- Allows controlled co-adaptation

**Phase 3: Joint Updates (Epochs 21+)**
- Update Cypher Generator every epoch
- Update Orchestrator every epoch (or every 2 epochs)
- Continue using EMA version for evaluations
- Full co-adaptation with stable evaluation

#### Strategy 4: Reward Normalization

Prevent reward inflation/deflation as agents improve:

```python
# Track reward statistics with running mean/std
reward_mean = running_mean(rewards, window=100)
reward_std = running_std(rewards, window=100)

# Normalize and clip
normalized_reward = (reward - reward_mean) / (reward_std + 1e-8)
clipped_reward = np.clip(normalized_reward, -10, 10)
```

#### Strategy 5: Validation Set Anchoring

Detect reward drift using fixed validation set:

```python
# Every 5 epochs
if epoch % 5 == 0:
    val_metrics = evaluate_on_validation_set(
        cypher_generator, 
        orchestrator_eval,
        fixed_questions=val_questions  # Same 100 questions each time
    )
    
    # Detect reward inflation
    if val_metrics['answer_quality'] < train_metrics['answer_quality'] - 0.2:
        logger.warning("Reward inflation detected!")
        # Mitigation: reduce learning rate or reset EMA
```

**Validation Metrics**:
- Answer quality on fixed questions (should improve over time)
- Data quality on fixed questions (should improve over time)
- Correlation between train and val metrics (should stay high)
- Evaluation consistency (same question → similar scores across epochs)

#### Implementation: Update Schedule Function

```python
def should_update_orchestrator(epoch: int, total_epochs: int) -> bool:
    """
    Determine if Orchestrator should be updated this epoch
    
    Returns:
        bool: True if Orchestrator should be updated
    """
    # Phase 1: Warm-up (first 5 epochs)
    if epoch < 5:
        return False
    
    # Phase 2: Alternating (epochs 5-20)
    elif epoch < 20:
        return epoch % 3 == 0  # Every 3rd epoch
    
    # Phase 3: Joint updates (epoch 20+)
    else:
        # Update every epoch for Easy stage, every 2 for Medium/Hard
        if current_stage == 'easy':
            return True
        else:
            return epoch % 2 == 0

def update_ema_model(ema_model, train_model, decay: float = 0.99):
    """Update EMA model parameters"""
    with torch.no_grad():
        for ema_param, train_param in zip(ema_model.parameters(), 
                                            train_model.parameters()):
            ema_param.data.mul_(decay).add_(train_param.data, alpha=1 - decay)
```

#### Monitoring for Circular Dependency Issues

Track these metrics to detect problems:

1. **Reward Drift**: Train vs validation reward gap
2. **Evaluation Consistency**: Same input → similar scores over time
3. **Score Inflation**: Average scores increasing without performance improvement
4. **Agent Divergence**: Cypher and Orchestrator rewards moving in opposite directions

**Warning Signs**:
- ⚠️ Validation performance decreasing while training rewards increase
- ⚠️ Orchestrator giving increasingly high scores to same outputs
- ⚠️ Cypher Generator reward increasing but answer quality flat
- ⚠️ High variance in evaluation scores for similar trajectories

---

### 4.1 Curriculum Stages

**Definition**: Stages based on trajectory length and subgraph complexity

| Stage | Max Hops | Max Turns | Target Success | Trajectory Length | Subgraph Size |
|-------|----------|-----------|----------------|-------------------|---------------|
| Easy | 2 | 3 | 0.7 | 1-2 steps | 10-50 nodes |
| Medium | 3 | 4 | 0.5 | 2-3 steps | 50-200 nodes |
| Hard | 5 | 5 | 0.4 | 3-5 steps | 200+ nodes |

**Progression**:
- Advance: success_rate > target + 0.1 for 100 episodes
- Regress: success_rate < target - 0.2 for 100 episodes

**Stage-Specific Training**:
- Each stage trains BOTH agents with same paradigm
- Only difference: curriculum constraints in Orchestrator question generation
- Experience buffer accumulates across all stages

---

### 4.2 Training Loop (One Epoch) - WITH STABILITY MECHANISMS

```python
# ============================================================================
# INITIALIZATION (done once at training start)
# ============================================================================
orchestrator_train = OrchestratorAgent()  # Trainable version
orchestrator_eval = copy.deepcopy(orchestrator_train)  # EMA version for evaluation
ema_decay = 0.99

reward_tracker = RunningStats(window=100)  # For reward normalization
val_questions = load_validation_set(100)  # Fixed questions for drift detection

# ============================================================================
# EPOCH LOOP
# ============================================================================
for epoch in range(num_epochs):
    
    # ------------------------------------------------------------------------
    # 1. Question Generation (using TRAINABLE Orchestrator)
    # ------------------------------------------------------------------------
    questions = orchestrator_train.generate_questions(
        num_questions=512,
        difficulty=current_stage,
        scope_constraints=experience_buffer.get_scope_constraints(),
        recent_questions=recent_questions[-20:]
    )
    
    # ------------------------------------------------------------------------
    # 2. Rollout Collection (for each question)
    # ------------------------------------------------------------------------
    trajectories = []
    for question in questions:
        # Cypher Generator explores KG (multi-step, up to 5 queries)
        trajectory = cypher_generator.explore(
            question=question,
            max_steps=5,
            learned_rules=experience_buffer.get_relevant_patterns(question)
        )
        
        # Orchestrator evaluates DATA QUALITY (using EMA Evaluator for stability)
        data_quality_eval = orchestrator_eval.evaluate_data_quality(
            question=question,
            trajectory=trajectory,
            known_semantic_issues=experience_buffer.get_semantic_issues(question)
        )
        # Returns: {
        #   'data_quality_score': float,
        #   'relevance_score': float,
        #   'completeness_score': float,
        #   'trajectory_quality_score': float,
        #   'problematic_regions': list,
        #   'semantic_issues': list,
        #   'doubt_level': float
        # }
        
        # Orchestrator synthesizes answer (using TRAINABLE Orchestrator)
        answer = orchestrator_train.synthesize_answer(
            question=question,
            trajectory=trajectory,
            data_quality_feedback=data_quality_eval
        )
        
        # Orchestrator evaluates ANSWER QUALITY (using EMA Evaluator for stability)
        answer_quality_eval = orchestrator_eval.evaluate_answer_quality(
            question=question,
            answer=answer,
            retrieved_data=trajectory
        )
        # Returns: {
        #   'score': float,
        #   'correctness': float,
        #   'completeness': float,
        #   'clarity': float,
        #   'accuracy': float
        # }
        
        trajectories.append({
            'question': question,
            'trajectory': trajectory,
            'data_quality': data_quality_eval,
            'answer': answer,
            'answer_quality': answer_quality_eval
        })
    
    # ------------------------------------------------------------------------
    # 3. Compute Rewards (with normalization)
    # ------------------------------------------------------------------------
    # Cypher Generator rewards
    cypher_rewards = []
    for traj in trajectories:
        reward = compute_cypher_reward(
            trajectory=traj['trajectory'],
            answer_quality=traj['answer_quality']['score'],
            data_quality=traj['data_quality']['data_quality_score'],
            trajectory_quality=traj['data_quality']['trajectory_quality_score'],
            doubt_level=traj['data_quality']['doubt_level']
        )
        cypher_rewards.append(reward)
    
    # Normalize Cypher rewards
    cypher_rewards = reward_tracker.normalize(cypher_rewards, agent='cypher')
    
    # Orchestrator rewards (for question generation and answer synthesis)
    orchestrator_gen_rewards = []
    orchestrator_synth_rewards = []
    for traj in trajectories:
        # Question generation reward
        gen_reward = compute_orchestrator_gen_reward(
            question=traj['question'],
            answerability=(traj['answer_quality']['score'] > 0.5),
            difficulty=current_stage,
            diversity_score=compute_diversity(traj['question'], recent_questions)
        )
        orchestrator_gen_rewards.append(gen_reward)
        
        # Answer synthesis reward
        synth_reward = compute_orchestrator_synth_reward(
            answer_quality=traj['answer_quality']['score'],
            data_utilization=compute_data_utilization(traj['answer'], traj['trajectory'])
        )
        orchestrator_synth_rewards.append(synth_reward)
    
    # Normalize Orchestrator rewards
    orchestrator_gen_rewards = reward_tracker.normalize(orchestrator_gen_rewards, agent='orch_gen')
    orchestrator_synth_rewards = reward_tracker.normalize(orchestrator_synth_rewards, agent='orch_synth')
    
    # ------------------------------------------------------------------------
    # 4. Register Datasets with DatasetRegistry
    # ------------------------------------------------------------------------
    register_dataset('cypher_generator', trajectories, cypher_rewards)
    register_dataset('orchestrator_gen', questions, orchestrator_gen_rewards)
    register_dataset('orchestrator_synth', trajectories, orchestrator_synth_rewards)
    
    # ------------------------------------------------------------------------
    # 5. Train Cypher Generator (EVERY epoch)
    # ------------------------------------------------------------------------
    cypher_metrics = train_cypher_generator(
        dataset='cypher_generator',
        num_epochs=1,
        trainer=cypher_trainer
    )
    logger.info(f"Epoch {epoch}: Cypher Generator trained. Avg reward: {cypher_metrics['avg_reward']:.3f}")
    
    # ------------------------------------------------------------------------
    # 6. Train Orchestrator (CONDITIONAL - based on phase)
    # ------------------------------------------------------------------------
    if should_update_orchestrator(epoch, current_stage):
        orch_metrics = train_orchestrator(
            gen_dataset='orchestrator_gen',
            synth_dataset='orchestrator_synth',
            num_epochs=1,
            trainer=orchestrator_trainer
        )
        logger.info(f"Epoch {epoch}: Orchestrator trained. Gen reward: {orch_metrics['gen_reward']:.3f}, Synth reward: {orch_metrics['synth_reward']:.3f}")
        
        # Update EMA evaluator (slowly)
        update_ema_model(orchestrator_eval, orchestrator_train, decay=ema_decay)
        logger.info(f"Epoch {epoch}: EMA evaluator updated with decay={ema_decay}")
    else:
        logger.info(f"Epoch {epoch}: Orchestrator update skipped (phase={get_training_phase(epoch)})")
    
    # ------------------------------------------------------------------------
    # 7. Update Experience Buffer
    # ------------------------------------------------------------------------
    # Extract good patterns from high-reward episodes
    high_reward_episodes = [t for t, r in zip(trajectories, cypher_rewards) if r > 0.7]
    experience_buffer.extract_good_patterns(high_reward_episodes)
    
    # Extract bad data regions from low data quality episodes
    low_quality_episodes = [t for t in trajectories if t['data_quality']['data_quality_score'] < 0.4]
    experience_buffer.extract_bad_data_regions(low_quality_episodes)
    
    # Extract semantic ambiguities from high doubt episodes
    high_doubt_episodes = [t for t in trajectories if t['data_quality']['doubt_level'] > 0.6]
    experience_buffer.extract_semantic_ambiguities(high_doubt_episodes)
    
    logger.info(f"Epoch {epoch}: Experience buffer updated. Total patterns: {len(experience_buffer)}")
    
    # ------------------------------------------------------------------------
    # 8. Validation Check (every 5 epochs - detect reward drift)
    # ------------------------------------------------------------------------
    if epoch % 5 == 0:
        val_metrics = validate_on_fixed_set(
            cypher_generator=cypher_generator,
            orchestrator_eval=orchestrator_eval,
            questions=val_questions
        )
        
        # Check for reward inflation
        train_avg_answer_quality = np.mean([t['answer_quality']['score'] for t in trajectories])
        val_avg_answer_quality = val_metrics['avg_answer_quality']
        
        if val_avg_answer_quality < train_avg_answer_quality - 0.2:
            logger.warning(f"⚠️ Reward inflation detected! Train: {train_avg_answer_quality:.3f}, Val: {val_avg_answer_quality:.3f}")
            # Mitigation: reduce learning rate or increase EMA decay
            ema_decay = min(0.995, ema_decay + 0.005)  # Slow down EMA updates
        
        # Log validation metrics
        logger.info(f"Epoch {epoch}: Validation - Answer Quality: {val_avg_answer_quality:.3f}, Data Quality: {val_metrics['avg_data_quality']:.3f}")
    
    # ------------------------------------------------------------------------
    # 9. Check Curriculum Progression
    # ------------------------------------------------------------------------
    success_rate = np.mean([t['answer_quality']['score'] > 0.7 for t in trajectories])
    should_advance, should_regress = check_curriculum_progression(
        success_rate=success_rate,
        current_stage=current_stage,
        target_success=curriculum_targets[current_stage]
    )
    
    if should_advance:
        current_stage = advance_stage(current_stage)
        logger.info(f"🎉 Advancing to {current_stage} stage!")
    elif should_regress:
        current_stage = regress_stage(current_stage)
        logger.warning(f"⚠️ Regressing to {current_stage} stage")
    
    # ------------------------------------------------------------------------
    # 10. Save Checkpoints and Metrics
    # ------------------------------------------------------------------------
    if epoch % 10 == 0:
        save_checkpoint(
            epoch=epoch,
            cypher_generator=cypher_generator,
            orchestrator_train=orchestrator_train,
            orchestrator_eval=orchestrator_eval,
            experience_buffer=experience_buffer,
            reward_tracker=reward_tracker,
            current_stage=current_stage
        )
    
    # Log metrics
    log_metrics(
        epoch=epoch,
        cypher_metrics=cypher_metrics,
        orchestrator_metrics=orch_metrics if should_update_orchestrator(epoch, current_stage) else None,
        success_rate=success_rate,
        avg_answer_quality=train_avg_answer_quality,
        avg_data_quality=np.mean([t['data_quality']['data_quality_score'] for t in trajectories]),
        avg_trajectory_length=np.mean([len(t['trajectory']) for t in trajectories])
    )
```

**Key Points**: 
1. **EMA Evaluator**: All evaluations use slow-moving EMA version for stability
2. **Trainable Orchestrator**: Question generation and answer synthesis use trainable version
3. **Asymmetric Updates**: Cypher Generator updates every epoch, Orchestrator conditionally
4. **Reward Normalization**: Prevents reward drift and inflation
5. **Validation Anchoring**: Detects circular dependency issues early
6. **Phased Training**: Different update frequencies based on training phase

---

## Implementation Checklist

### Core Components
- [ ] `agents/cypher_generator_agent.py` - MultiStepCypherAgent
  - [ ] Prompt includes bad data regions to avoid
  - [ ] State includes learned rules with bad regions
  
- [ ] `agents/orchestrator_agent.py` - OrchestratorAgent (4 roles)
  - [ ] Role 1: Question Generator (with scope constraints)
  - [ ] Role 2: Data Quality Evaluator (NEW)
  - [ ] Role 3: Answer Synthesizer
  - [ ] Role 4: Answer Quality Evaluator
  
- [ ] `agents/experience_buffer.py` - ExperienceBuffer
  - [ ] Extract bad data regions
  - [ ] Extract semantic ambiguities (NEW)
  - [ ] Provide scope constraints for question generation
  - [ ] Provide semantic warnings for Cypher generation
  
- [ ] `environments/graph_reasoning_env.py` - GraphReasoningEnvironment
  - [ ] Add data_summary to observations

### Reward Functions
- [ ] `rewards/cypher_reward.py` - cypher_generator_reward_fn
  - [ ] Include data_quality_score (25%)
  - [ ] Include trajectory_quality_score (20%)
  - [ ] Add data_quality_penalty
  - [ ] Add semantic_ambiguity_penalty (NEW)
  - [ ] Track doubt_level from Orchestrator
  
- [ ] `rewards/orchestrator_reward.py` - orchestrator_reward_fn
  - [ ] Generation mode: add scope_adherence (10%)
  - [ ] Synthesis mode: use answer_quality + data_utilization

### Training Scripts
- [ ] `train_collaborative_system.py` - Main orchestration
  - [ ] Two-stage Orchestrator evaluation
  - [ ] Experience buffer updates for bad regions
  - [ ] EMA evaluator initialization and updates
  - [ ] Phased training schedule (warm-up, alternating, joint)
  - [ ] Reward normalization with running statistics
  - [ ] Validation set anchoring for drift detection
  
- [ ] `train_orchestrator_rl.py` - Orchestrator PPO training
- [ ] `train_cypher_rl.py` - Cypher Generator PPO training

### Utilities
- [ ] `utils/prompt_builder.py` - Dynamic prompt construction
  - [ ] Schema filtering (600 tokens for Cypher, 400 for Orchestrator)
  - [ ] History compression with data quality indicators
  
- [ ] `utils/schema_utils.py` - Schema filtering
  - [ ] Scope constraint generation
  
- [ ] `utils/data_quality_evaluator.py` - Data quality evaluation (NEW)
  - [ ] Relevance scoring
  - [ ] Completeness scoring
  - [ ] Problematic region detection
  
- [ ] `utils/data_utilization.py` - Compute how well data is used in answer

- [ ] `utils/training_stability.py` - Circular dependency mitigation (NEW)
  - [ ] EMA model update function
  - [ ] Reward normalization with running statistics
  - [ ] Training phase determination (warm-up, alternating, joint)
  - [ ] Validation set evaluation
  - [ ] Reward drift detection
  
- [ ] `utils/metrics_utils.py` - Logging and visualization
  - [ ] Track train vs validation metrics
  - [ ] Detect reward inflation
  - [ ] Visualize agent co-adaptation

### Configuration
- [ ] `config/ppo_collaborative.yaml` - PPO hyperparameters
- [ ] `scripts/launch_training.sh` - Full training pipeline

---

## Key Design Principles

1. **Explicit vs Implicit Rules**:
   - **Prompt = Explicit**: Syntax rules, format requirements, scope constraints, bad regions to avoid
   - **Reward = Implicit**: Quality preferences, speed preferences, efficiency preferences, data quality preferences

2. **State in Prompt**:
   - Question, history, schema, learned rules all included in prompt
   - State is the observation that guides agent behavior
   - For 14B model: strict token budget management (2400 tokens max)

3. **Scope Constraints**:
   - Orchestrator question generation has explicit scope (allowed node/edge types)
   - Bad data regions from experience buffer enforce scope
   - Prevents out-of-scope questions

4. **Two-Stage Orchestrator Evaluation**:
   - Stage 1: Data Quality (evaluates trajectory and retrieved data)
   - Stage 2: Answer Quality (evaluates final synthesized answer)
   - Both feed into Cypher Generator reward

5. **Different Rewards for Same Rollout**:
   - Cypher Generator: Focuses on data quality, trajectory quality, correctness, efficiency, speed
   - Orchestrator: Focuses on answer quality, data utilization, scope adherence

5.5. **Circular Dependency Mitigation**:
   - EMA evaluator provides stable reward signal
   - Asymmetric update frequencies prevent oscillation
   - Phased training (warm-up → alternating → joint)
   - Reward normalization prevents drift
   - Validation set anchoring detects inflation

6. **Data Quality Feedback Loop**:
   - Low-quality data regions identified by Orchestrator
   - Stored in experience buffer
   - Injected into prompts as "avoid" rules
   - Cypher Generator learns to avoid bad regions

7. **Contextual Answers per Database**:
   - Schema filtering adapts to available node/edge types
   - Scope constraints based on database characteristics
   - Experience buffer learns database-specific patterns

8. **Three-Stage Curriculum**:
   - Easy/Medium/Hard based on trajectory length and subgraph complexity
   - Same training paradigm for all stages
   - Progressive difficulty through curriculum constraints

---

## Expected Outcomes

### After Easy Stage (10 epochs, ~1 week)
- Success rate: > 80% (based on answer_quality > 0.7)
- Data quality: > 0.8 (clean, relevant data)
- Avg execution time: < 300ms
- Avg trajectory length: 1-2 steps
- Bad regions identified: 5-10 patterns

### After Medium Stage (15 epochs, ~1 week)
- Success rate: > 60%
- Data quality: > 0.7
- Avg execution time: < 500ms
- Avg trajectory length: 2-3 steps
- Bad regions identified: 15-20 patterns

### After Hard Stage (20 epochs, ~1 week)
- Success rate: > 50%
- Data quality: > 0.6
- Avg execution time: < 800ms
- Avg trajectory length: 3-5 steps
- Bad regions identified: 25-30 patterns

### Final System Capabilities
- Answers complex biomedical questions
- Efficient query generation (< 500ms avg)
- High data quality (avoids confusing/bad regions)
- Self-aware (accurate self-evaluation)
- Continuously learning (experience buffer with good and bad patterns)
- Database-adaptive (contextual answers based on available data)

---

## Next Steps

1. **Implement Core Agents** (Days 1-4)
   - MultiStepCypherAgent with bad region awareness
   - OrchestratorAgent with 4 roles (added data quality evaluator)
   - ExperienceBuffer with bad region extraction

2. **Implement Environment** (Day 5)
   - GraphReasoningEnvironment with data summaries
   - Test against live Neo4j

3. **Implement Rewards** (Days 6-7)
   - cypher_generator_reward_fn (with data_quality and trajectory_quality)
   - orchestrator_reward_fn (with scope_adherence)
   - data_quality evaluation logic

4. **Implement Training Loop** (Days 8-10)
   - Main orchestration script with two-stage evaluation
   - Individual training scripts
   - Dataset registration

5. **Test Integration** (Day 11)
   - Mini training run (10 questions, 2 epochs)
   - Verify two-stage evaluation works
   - Check bad region extraction

6. **Launch Full Training** (Days 12+)
   - Start with Easy stage
   - Monitor data quality scores
   - Track bad region accumulation
   - Progress through curriculum

**Total Estimated Time**: 4-5 weeks from implementation start to trained models

---

## Appendix: Semantic Ambiguity Discovery Example

### Scenario: Discovering that [:regulates] has ambiguous definition

**Episode 1** (Early training, Easy stage):
```
Question: "What genes directly regulate INS expression?"

Cypher Generator Action:
  MATCH (g:gene)-[r:regulates]->(target:gene {name: 'INS'}) 
  RETURN g.name

Result: 47 genes returned

Orchestrator Data Quality Evaluation:
  - Checks retrieved data
  - Notices question asks for "directly regulate"
  - Examines evidence: sees mix of "co-expression", "pathway membership", "direct transcription"
  - Realizes [:regulates] includes indirect associations
  - Doubt level: 0.7 (high skepticism)
  - Semantic issue identified:
    * Edge: [:regulates]
    * Issue: "ambiguous_definition"
    * Evidence: "Mixed evidence types suggest indirect associations included"
    * Confidence: 0.8

Orchestrator Answer Synthesis:
  - Synthesizes answer but acknowledges uncertainty
  - "47 genes are associated with INS regulation, but only ~5 appear to be direct transcriptional regulators"

Orchestrator Answer Evaluation:
  - Score: 0.4 (low - answer is uncertain due to data ambiguity)

Cypher Generator Reward:
  - answer_quality: 0.4
  - data_quality: 0.4 (low due to semantic ambiguity)
  - trajectory_quality: 0.5 (reasonable strategy, couldn't predict ambiguity)
  - semantic_ambiguity_penalty: 0.035 (0.05 * 0.7 doubt)
  - Final reward: ~0.35 (LOW)

Experience Buffer Update:
  - Stores semantic ambiguity:
    * [:regulates] has ambiguous definition
    * Confidence: 0.8
    * Recommendation: "Filter by evidence_type='direct transcription'"
```

**Episode 2** (Later in Easy stage):
```
Question: "Which transcription factors directly regulate PPARG?"

Cypher Generator sees in prompt:
  WARNINGS - SEMANTIC AMBIGUITIES:
  ⚠️ [:regulates]: Includes indirect associations, not just direct regulation.
     For "direct" questions, add filter: WHERE r.evidence_type = 'direct transcription'
     Confidence: 0.8

Cypher Generator Action (learns from warning):
  MATCH (g:gene)-[r:regulates]->(target:gene {name: 'PPARG'})
  WHERE r.evidence_type = 'direct transcription'
  RETURN g.name

Result: 8 genes returned (filtered, more precise)

Orchestrator Data Quality Evaluation:
  - Checks retrieved data
  - Question asks for "directly regulate"
  - All results have evidence_type = 'direct transcription' ✓
  - Data is precise and relevant
  - Doubt level: 0.2 (low - data looks good)
  - Semantic issue: Same [:regulates] edge, but properly filtered
  - Confidence in semantic issue: 0.9 (increased from 0.8)

Orchestrator Answer Synthesis:
  - "8 transcription factors directly regulate PPARG: ..."
  - Clear, confident answer

Orchestrator Answer Evaluation:
  - Score: 0.85 (high - answer is precise and confident)

Cypher Generator Reward:
  - answer_quality: 0.85
  - data_quality: 0.9 (high - proper filtering)
  - trajectory_quality: 0.9 (excellent - used semantic warning correctly)
  - semantic_ambiguity_penalty: 0.01 (0.05 * 0.2 doubt - minimal)
  - Final reward: ~0.82 (HIGH)

Experience Buffer Update:
  - Updates semantic ambiguity:
    * [:regulates] confidence: 0.8 → 0.9 (confirmed with more evidence)
    * Frequency: 1 → 2
```

**Episode 3** (Medium stage):
```
Question: "What genes are involved in insulin signaling regulation?"

Cypher Generator sees warning about [:regulates] but question doesn't ask for "direct"

Cypher Generator Action (smart decision):
  MATCH (g:gene)-[r:regulates]->(pathway:pathway {name: 'insulin signaling'})
  RETURN g.name
  // No evidence_type filter because question is broader

Result: 120 genes (includes both direct and indirect)

Orchestrator Data Quality Evaluation:
  - Question asks "involved in regulation" (broad)
  - [:regulates] edge appropriate here (broad definition matches broad question)
  - Doubt level: 0.1 (low - data matches question intent)

Cypher Generator Reward:
  - answer_quality: 0.8
  - data_quality: 0.85
  - semantic_ambiguity_penalty: 0.005 (minimal - appropriate use)
  - Final reward: ~0.78 (HIGH)

Key Learning: Agent learns WHEN to use ambiguous edges (broad questions) vs WHEN to filter (specific questions)
```

### Key Insights from This Process:

1. **Discovery through Experience**: Cannot know upfront that [:regulates] is ambiguous
2. **Orchestrator's Doubt**: Critical signal that something is semantically wrong
3. **Evidence-Based**: Uses actual data properties (evidence_type) to identify ambiguity
4. **Confidence Growth**: Semantic issues gain confidence with repeated observations
5. **Context-Dependent**: Learns when ambiguous edges are appropriate vs problematic
6. **Reward Shaping**: Low rewards for misuse, high rewards for proper handling
7. **Feedback Loop**: Experience buffer → Prompt warnings → Better behavior → Higher rewards

---

## Summary of Key Fixes

### ✅ Fixed Issues:

1. **Orchestrator now evaluates DATA QUALITY** (NEW Role 2)
   - Evaluates relevance, completeness, consistency of retrieved data
   - Evaluates trajectory effectiveness
   - Identifies problematic regions

2. **Cypher Generator reward includes DATA QUALITY** (25% of reward)
   - Gets feedback on data quality from Orchestrator
   - Gets feedback on trajectory quality from Orchestrator
   - Learns to retrieve high-quality, relevant data

3. **Experience buffer tracks BAD DATA REGIONS**
   - Extracts problematic node/edge combinations
   - Provides "avoid" rules in prompts
   - Enables learning from mistakes

4. **Orchestrator question generation has SCOPE CONSTRAINTS**
   - Explicit allowed node/edge types
   - Explicit regions to avoid
   - Prevents out-of-scope questions

5. **Token budget optimized for 14B model**
   - Cypher Generator: 2400 tokens (reduced from 2500)
   - Orchestrator: 1800 tokens for question gen, 2000 for evaluation
   - Schema: 600 tokens for Cypher, 400 for Orchestrator

6. **Two-stage Orchestrator evaluation**
   - Stage 1: Data Quality (before synthesis)
   - Stage 2: Answer Quality (after synthesis)
   - Richer feedback for Cypher Generator

7. **Database-adaptive design**
   - Schema filtering adapts to available types
   - Scope constraints based on database
   - Experience buffer learns database-specific patterns

8. **Semantic ambiguity discovery** (NEW)
   - Orchestrator actively doubts data when definitions seem inconsistent
   - Identifies edges/nodes with definitions differing from common understanding
   - Cannot be known upfront - discovered through experience
   - Example: [:regulates] includes indirect associations, not just direct regulation
   - Stored in experience buffer with confidence scores
   - Fed back into prompts as warnings
   - Cypher Generator penalized for using ambiguous edges without proper filtering

9. **Circular dependency mitigation** (NEW)
   - **EMA Evaluator**: Separate slow-moving model for stable evaluation (decay=0.99)
   - **Asymmetric Updates**: Cypher Generator every epoch, Orchestrator every 3 epochs
   - **Phased Training**: Warm-up (freeze Orch) → Alternating → Joint updates
   - **Reward Normalization**: Running statistics prevent reward drift/inflation
   - **Validation Anchoring**: Fixed question set detects evaluation inconsistency
   - **Monitoring**: Track train/val gap, score inflation, evaluation consistency
   - Prevents agents from gaming each other or reward collapse
