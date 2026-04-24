# Collaborative Multi-Agent Text2Cypher RL Training - Implementation Overview

> **Note**: This document provides a conceptual overview of the system design and key innovations. For detailed implementation including code examples, rllm framework integration specifics, and complete algorithms, refer to:
> - **IMPLEMENTATION_PLAN.md** - Detailed code examples, reward formulas, training loop pseudo-code
> - **FILE_STRUCTURE.md** - Complete file organization, rllm integration guide, dependencies

---

## Executive Summary

### Goal
Train two collaborative agents to answer biomedical questions using a knowledge graph (Pankbase) through reinforcement learning.

### Agents
1. **Cypher Generator**: Navigates the knowledge graph by generating multi-step Cypher queries to retrieve relevant data
2. **Orchestrator**: Generates training questions, evaluates data quality, synthesizes natural language answers, and evaluates answer quality

### Framework
Uses the **`rllm` framework** for RL training with Proximal Policy Optimization (PPO).

**Key rllm Components**:
- Agents inherit from `rllm.agents.agent.BaseAgent`
- Environment inherits from `rllm.environments.base.multi_turn_env.MultiTurnEnvironment`
- Reward functions return `rllm.rewards.reward_types.RewardOutput`
- Training uses `rllm.trainer.agent_trainer.AgentTrainer` with VERL backend
- Dataset management via `rllm.data.Dataset` and `DatasetRegistry`

### Training Approach
Curriculum learning with three stages: Easy → Medium → Hard, based on trajectory length and subgraph complexity.

### Key Innovation
The Orchestrator evaluates BOTH data quality AND answer quality, eliminating the need for an external judge. The system discovers semantic ambiguities in the knowledge graph through experience.

---

## System Architecture

### Training Flow
The system operates in a continuous loop where:

1. **Question Generation**: Orchestrator generates training questions within defined scope constraints
2. **Knowledge Graph Exploration**: Cypher Generator executes 1-5 queries to retrieve relevant data
3. **Data Quality Evaluation**: Orchestrator assesses the quality and relevance of retrieved data
4. **Answer Synthesis**: Orchestrator combines retrieved data into a natural language answer
5. **Answer Quality Evaluation**: Orchestrator evaluates the final answer quality
6. **Reward Computation**: Both agents receive rewards based on multiple quality metrics
7. **Policy Updates**: Both agents are trained using PPO to improve their policies
8. **Experience Accumulation**: Successful patterns and problematic regions are stored for future reference

---

## Phase 0: Setup (Completed)

### Data Preparation
- Source dataset contains 6,002 question-Cypher pairs from biomedical domain
- Data split into training and validation sets in Parquet format
- Questions cover various biomedical entities: genes, SNPs, diseases, proteins, cell types

### Model Selection
- **Cypher Generator**: Qwen2.5-Coder-14B (specialized for code generation)
- **Orchestrator**: Qwen2.5-14B (general-purpose language model)

### Supervised Fine-Tuning (SFT)
- Cypher Generator pre-trained for 3 epochs on question-Cypher pairs
- Achieves 85-90% syntax accuracy before RL training begins
- Provides strong initialization for RL phase

---

## Phase 1: Agent Implementation

### Cypher Generator Agent

#### Purpose
Multi-step knowledge graph navigator that generates syntactically correct and semantically meaningful Cypher queries.

#### State Space
The agent maintains awareness of:
- Original natural language question
- History of previously executed queries
- Execution results with timing information
- Current step number (out of maximum 5 steps)
- Learned rules from experience buffer (good patterns and regions to avoid)

#### Action Space
At each step, the agent can:
- Generate a new Cypher query to retrieve additional information
- Output a "DONE" signal when sufficient data has been retrieved

#### Prompt Design Philosophy
The prompt is carefully constructed within a 2,450 token budget:
- **System Rules (200 tokens)**: Explicit syntax requirements and performance guidelines
  - Cypher syntax: relationships MUST have variables `[r:type]` not `[:type]`
  - WHERE clause REQUIRED for filtering (never return ALL nodes)
  - Return format: `WITH collect(DISTINCT ...) AS nodes, collect(DISTINCT ...) AS edges RETURN nodes, edges;`
  - Output "DONE" when sufficient data retrieved
  
- **Learned Rules (200 tokens)**: Patterns extracted from successful episodes and warnings about problematic regions
  - Top 3 good patterns: Fast queries, high-yield, optimal stopping
  - Top 2 warnings: Bad data regions, semantic ambiguities
  - Example: "⚠️ [:regulates] includes indirect associations. For 'direct' questions, filter by evidence_type"
  
- **Schema Information (600 tokens)**: Filtered to show only relevant node and edge types for the current question
  - Only node/edge types relevant to question
  - Key properties only (id, name, chr, etc.)
  - Relationship directions
  
- **History (1,200 tokens)**: Compressed representation of previous steps with quality feedback
  - Last 2 steps: full detail with data quality feedback
  - Older steps: summarized
  - Execution time indicators: ⚡(<100ms) ○(<500ms) △(<1000ms) ✗(>1000ms)
  - Data quality indicators: ✓(good) ○(ok) ✗(poor)
  - Semantic warnings: ⚠️ if ambiguous edge used
  
- **Question and Instructions (250 tokens)**: Current task and scope reminders

#### Key Features
- Learns to avoid "bad data regions" (node/edge combinations that return confusing data)
- Receives warnings about semantic ambiguities discovered through experience
- Balances between exploration (retrieving more data) and exploitation (stopping when sufficient)

#### Reward Components
The reward function balances multiple objectives:
- **Answer Quality (25%)**: Quality of final answer produced by Orchestrator
- **Data Quality (25%)**: Relevance and completeness of retrieved data
- **Trajectory Quality (20%)**: Effectiveness of the search strategy
- **Cypher Correctness (15%)**: Syntax validity and execution success
- **Retrieval Efficiency (10%)**: Amount of data retrieved per query
- **Execution Speed (10%)**: Query performance in milliseconds

Additional penalties for:
- Taking too many steps
- Stopping too early or too late
- Retrieving low-quality data
- Using semantically ambiguous edges without proper filtering

---

### Orchestrator Agent

The Orchestrator plays four distinct roles in the training system.

#### Role 1: Question Generator (Training Time)

**Purpose**: Generate diverse, answerable training questions within scope to guide the Cypher Generator's learning.

**Inputs Considered**:
- Knowledge graph schema (filtered to core types)
- Current difficulty level (easy/medium/hard)
- Curriculum constraints (maximum hops, focus areas)
- Scope constraints (allowed node/edge types, regions to avoid)
- Recent questions (to ensure diversity)

**Prompt Design** (1,800 tokens):
- Schema summary showing available entity and relationship types
- Curriculum constraints defining current difficulty parameters
- Scope constraints listing allowed and prohibited patterns
- Recent questions to avoid repetition
- Task instructions with requirements per difficulty level

**Reward Components**:
- **Answerability (40%)**: Did the Cypher Generator successfully answer the question?
- **Difficulty Appropriateness (30%)**: Is success rate around 60% (challenging but achievable)?
- **Diversity (20%)**: Is the question different from recent ones?
- **Scope Adherence (10%)**: Did it stay within allowed node/edge types?

#### Role 2: Data Quality Evaluator (Before Synthesis)

**Purpose**: Evaluate the quality of retrieved data, assess trajectory effectiveness, and identify semantic ambiguities in the knowledge graph schema.

**Inputs Considered**:
- Original question
- Complete Cypher trajectory (all queries executed)
- Retrieved data summaries
- Execution times and result counts
- Previously identified semantic issues from experience buffer

**Prompt Design** (2,200 tokens):
- Question being answered
- Detailed trajectory with data summaries
- Known semantic issues for context
- Evaluation criteria and instructions

**Evaluation Dimensions**:
1. **Relevance**: Does the retrieved data help answer the question?
2. **Completeness**: Is sufficient data retrieved to answer comprehensively?
3. **Consistency**: Is the data clean, consistent, and trustworthy?
4. **Trajectory Quality**: Was the search strategy effective?
5. **Semantic Ambiguity Detection**: Do edge/node definitions differ from common understanding?
6. **Problematic Regions**: Are there questionable data patterns?

**Key Innovation - Doubt Level**:
The evaluator quantifies its skepticism about data appropriateness. High doubt indicates potential semantic ambiguities that should be investigated and stored for future reference.

**Outputs**:
- Numerical scores for each dimension
- List of problematic regions encountered
- Identified semantic issues with evidence and recommendations
- Doubt level indicating confidence in data appropriateness

#### Role 3: Answer Synthesizer (After Data Evaluation)

**Purpose**: Convert retrieved knowledge graph data into clear, accurate natural language answers.

**Inputs Considered**:
- Original question
- Retrieved data from all trajectory steps
- Data quality feedback from Role 2
- Formatting and presentation guidelines

**Prompt Design** (2,000 tokens):
- Question being answered
- Formatted data summaries from trajectory
- Data quality assessment (relevance, completeness scores)
- Task instructions for synthesis

**Synthesis Guidelines**:
- Format data into clear natural language
- Add biological interpretation and context when appropriate
- Acknowledge limitations if data is incomplete
- Cite specific numbers and entities from retrieved data
- Focus on most relevant information

**Reward Components**:
- **Answer Quality (70%)**: Score from Role 4's evaluation
- **Data Utilization (30%)**: How effectively the retrieved data is incorporated

#### Role 4: Answer Quality Evaluator (After Synthesis)

**Purpose**: Objectively evaluate the quality of the final synthesized answer.

**Inputs Considered**:
- Original question
- Synthesized answer
- Evaluation criteria and rubric

**Prompt Design** (1,500 tokens):
- Question being answered
- Complete synthesized answer
- Evaluation criteria with examples
- Output format specification

**Evaluation Dimensions**:
1. **Correctness**: Does it answer the question asked?
2. **Completeness**: Is important information included?
3. **Clarity**: Is it well-formatted and understandable?
4. **Accuracy**: Are facts and numbers correct based on retrieved data?

**Output**:
A comprehensive score that becomes the primary reward signal for both agents, along with detailed reasoning about strengths and weaknesses.

---

### Experience Buffer

#### Purpose
Accumulate and retrieve learned patterns from training episodes to improve future performance.

#### Pattern Types Stored

**1. Fast Query Patterns** (from episodes with execution time < 200ms):
- Generalized query structures that execute quickly
- Context keywords indicating when to use these patterns
- Example insights like "For gene queries: Use MATCH + WHERE filter"

**2. High-Yield Patterns** (from episodes with many results):
- Query structures that efficiently return substantial data
- Patterns that maximize information retrieval per query

**3. Optimal Stopping Patterns** (from episodes with good stopping decisions):
- Heuristics for when to output DONE signal
- Recognition of data sufficiency indicators

**4. Bad Data Regions** (from episodes with data quality < 0.4):
- Node/edge type combinations that return confusing or low-quality data
- Context-specific warnings about when to avoid certain patterns
- Example: "Avoid [gene]-[:has_variant]->[variant] for expression questions"

**5. Semantic Ambiguities** (from episodes with doubt level > 0.6):
- Edge/node definitions that differ from common understanding
- Discovered through experience, not known upfront
- Includes confidence scores and recommendations for handling
- Example: "[:regulates] includes indirect associations, not just direct regulation"

#### Storage Strategy
- Maximum 100 patterns (25 per type) to maintain quality
- Each pattern tracks: type, structure, context, frequency, average reward, average data quality
- Least useful patterns removed when capacity reached (lowest frequency × reward)

#### Retrieval Strategy
- Context-aware matching based on question keywords
- Relevance scoring combines context overlap, frequency, and average reward
- Returns top 5 most relevant patterns for each query

#### Integration Points
- **Cypher Generator**: Receives top patterns including warnings in prompt
- **Orchestrator Question Generator**: Gets bad regions as scope constraints
- **Updated After Each Epoch**: High-reward episodes contribute good patterns, low-quality episodes contribute warnings

#### Semantic Ambiguity Discovery Process
This is a key innovation where the system learns that certain knowledge graph edges have definitions that differ from common biological understanding:

1. **Initial Episode**: Cypher Generator uses an edge naively
2. **Data Quality Evaluation**: Orchestrator notices inconsistency between question intent and retrieved data
3. **Doubt Signal**: High doubt level indicates potential semantic issue
4. **Evidence Collection**: Orchestrator examines data properties to identify the ambiguity
5. **Storage**: Semantic issue stored with confidence score and recommendation
6. **Future Episodes**: Warning appears in Cypher Generator prompt
7. **Confidence Growth**: Repeated observations increase confidence in the semantic issue
8. **Context Learning**: Agent learns when ambiguous edges are appropriate vs problematic

**Concrete Example: Discovering [:regulates] Ambiguity**

*Episode 1 (Early Training)*:
- Question: "What genes directly regulate INS expression?"
- Cypher Generator: `MATCH (g:gene)-[r:regulates]->(target:gene {name: 'INS'}) RETURN g.name`
- Result: 47 genes returned
- Orchestrator Data Eval: Examines evidence types in results
  - Sees mix: "co-expression", "pathway membership", "direct transcription"
  - Realizes [:regulates] includes indirect associations
  - Doubt level: 0.7 (high skepticism)
  - Identifies semantic issue with confidence 0.65 (above 0.6 threshold → stored)
- Reward: Low (0.35) due to data ambiguity
- Experience Buffer: Stores semantic ambiguity warning

*Episode 2 (Later Training)*:
- Question: "Which transcription factors directly regulate PPARG?"
- Cypher Generator sees warning in prompt:
  - "⚠️ [:regulates]: Includes indirect associations. For 'direct' questions, filter by evidence_type='direct transcription'"
- Cypher Generator: `MATCH (g:gene)-[r:regulates]->(target:gene {name: 'PPARG'}) WHERE r.evidence_type = 'direct transcription' RETURN g.name`
- Result: 8 genes (filtered, precise)
- Orchestrator Data Eval: All results have correct evidence type
  - Doubt level: 0.2 (low - data looks good)
  - Confirms semantic issue (confidence → 0.9)
- Reward: High (0.82) for proper handling
- Experience Buffer: Updates confidence in semantic issue

*Key Learning*: Agent learns WHEN to use ambiguous edges (broad questions) vs WHEN to filter (specific questions)

---

## Phase 2: Environment Implementation

### Graph Reasoning Environment

#### Purpose
Execute Cypher queries against Neo4j database and return structured results to the agent.

#### Key Responsibilities
- Initialize episodes with training questions
- Execute Cypher queries via Pankbase Neo4j endpoint (AWS Lambda)
- Track execution metrics (time, result count, success status)
- Maintain trajectory history across multiple steps
- Provide observations in structured format for agent decision-making

#### Observation Format
Each observation includes:
- Original question text
- Previous query executed
- Previous result with success status, data presence, result content, count, and timing
- Current turn number
- Complete history of queries and results

**Detailed Observation Structure**:
```
{
    'question': str,                    # Original NL question
    'previous_query': str,              # Last Cypher query executed
    'previous_result': {
        'success': bool,                # Query executed without errors
        'has_data': bool,               # Results returned (not empty)
        'result': dict,                 # Actual Neo4j result
        'num_results': int,             # Count of nodes/edges returned
        'execution_time_ms': float,     # Query execution time
        'data_summary': str             # Brief summary for prompt (NEW)
    },
    'turn': int,                        # Current step (1-5)
    'history': {
        'queries': list[str],           # All previous queries
        'results': list[dict]           # All previous results
    }
}
```

#### Integration with rllm Framework
Inherits from MultiTurnEnvironment base class to support:
- Episode reset for new questions
- Step-by-step query execution
- Reward computation integration
- Factory method for configuration-based instantiation

---

## Phase 3: Reward Function Design

### Design Philosophy

**Key Principle**: The Orchestrator evaluates BOTH data quality AND answer quality. Both evaluations feed into agent rewards, creating a rich feedback signal.

### Reward Distribution Across Agents

#### Cypher Generator Reward Breakdown
- Answer Quality: 25% (from Orchestrator's answer evaluation)
- Data Quality: 25% (from Orchestrator's data evaluation)
- Trajectory Quality: 20% (from Orchestrator's trajectory evaluation)
- Cypher Correctness: 15% (syntax validation and execution success)
- Retrieval Efficiency: 10% (data retrieved per query)
- Execution Speed: 10% (query performance)

#### Orchestrator Synthesis Reward Breakdown
- Answer Quality: 70% (from self-evaluation)
- Data Utilization: 30% (how well retrieved data is used)

#### Orchestrator Generation Reward Breakdown
- Answerability: 40% (did Cypher Generator succeed?)
- Difficulty Appropriateness: 30% (success rate around target)
- Diversity: 20% (different from recent questions)
- Scope Adherence: 10% (stayed within constraints)

### Critical Design Insights

**No External Judge Required**: The Orchestrator provides all evaluation signals, making the system self-contained.

**Two-Stage Evaluation**: Data quality evaluated BEFORE synthesis, answer quality evaluated AFTER synthesis. This separation provides richer feedback.

**Shared Reward Signal**: Both agents receive rewards influenced by the final answer quality, aligning their objectives.

**Experience-Based Learning**: Bad data regions and semantic ambiguities discovered through low-reward episodes inform future behavior.

---

## Phase 4: Training Orchestration

### Training Stability Strategy (Mitigating Circular Dependencies)

#### The Problem
Circular dependency risk: Orchestrator evaluates data quality → feeds into Cypher reward → updates Cypher Generator → changes data retrieval → Orchestrator sees different data → might change evaluation standards → potential oscillation or collapse.

#### Solution: Multi-Pronged Approach

**Strategy 1: EMA Evaluator (Primary Solution)**

Maintain two versions of the Orchestrator:
- **Trainable Orchestrator**: Updated via PPO for question generation and answer synthesis
- **EMA Evaluator**: Slow-moving version (decay=0.99) for stable data and answer evaluation

The EMA evaluator changes gradually, preventing sudden shifts in reward signals while still allowing adaptation over time. This is similar to target networks in TD3/SAC algorithms.

**EMA Update Formula**:
```
For each parameter:
  ema_param = 0.99 × ema_param + 0.01 × train_param
```

**Key Hyperparameters**:
- EMA decay: 0.99 (adjustable to 0.995 if drift detected)
- Update frequency: After each Orchestrator training step
- Initialization: Deep copy of trained Orchestrator at start

**Strategy 2: Asymmetric Update Frequencies**

Update agents at different rates based on task complexity:
- Cypher Generator: Every epoch (complex task requiring frequent updates)
- Orchestrator (Generation/Synthesis): Every 3 epochs (simpler task)
- Orchestrator (Evaluation): EMA updates only (stable evaluation needed)

**Strategy 3: Phased Training Schedule**

Progressive co-adaptation across three phases:

*Phase 1: Warm-up (Epochs 1-5)*
- Freeze Orchestrator completely
- Only train Cypher Generator
- Allows learning basic query patterns without moving target
- Uses base Orchestrator for all evaluations

*Phase 2: Alternating Updates (Epochs 6-20)*
- Update Cypher Generator every epoch
- Update Orchestrator every 3 epochs
- Use EMA version for all evaluations
- Enables controlled co-adaptation

*Phase 3: Joint Updates (Epochs 21+)*
- Update Cypher Generator every epoch
- Update Orchestrator every 1-2 epochs (depending on stage)
- Continue using EMA version for evaluations
- Full co-adaptation with stable evaluation baseline

**Strategy 4: Reward Normalization**

Track running statistics (mean and standard deviation) over a sliding window of recent episodes. Normalize all rewards to prevent drift and inflation as agents improve. Clip extreme values to maintain training stability.

**Normalization Formula**:
```
normalized_reward = (reward - running_mean) / (running_std + 1e-8)
clipped_reward = clip(normalized_reward, min=-10, max=10)
```

**Key Hyperparameters**:
- Window size: 100 episodes
- Separate statistics per agent (Cypher, Orchestrator Gen, Orchestrator Synth)
- Clipping range: [-10, 10]

**Strategy 5: Validation Set Anchoring**

Evaluate on a fixed set of 100 validation questions every 5 epochs. Compare validation performance to training performance to detect:
- Reward inflation (training scores increasing without real improvement)
- Evaluation drift (inconsistent scoring over time)
- Agent gaming (exploiting evaluation weaknesses)

When drift detected, increase EMA decay rate to slow down evaluator changes.

**Why Validation in RL?**

Unlike supervised learning, RL has unique challenges that make validation critical:

1. **Reward Hacking**: Agents can exploit evaluation weaknesses without actually improving
   - Example: Orchestrator gives high scores to please training loop, not for quality
   - Validation detects this: training rewards ↑ but validation performance ↓

2. **Circular Dependency**: In our system, Orchestrator evaluates Cypher Generator
   - If both agents co-adapt poorly, they might "agree" on bad behavior
   - Validation provides external ground truth anchor

3. **Non-Stationarity**: The "task distribution" changes as agents improve
   - Training questions generated by Orchestrator evolve over time
   - Validation on fixed questions shows true capability growth

4. **Model Selection**: Unlike SL where we pick lowest val loss, in RL we need to:
   - Identify best checkpoint (not just latest)
   - Detect when training has peaked (early stopping)
   - Monitor for catastrophic forgetting

5. **Evaluation Consistency**: Orchestrator's evaluation standards might drift
   - Validation shows if scores are inflating without real improvement
   - Enables calibration adjustments (EMA decay tuning)

**Key Hyperparameters**:
- Validation set size: 100 fixed questions (same questions every time)
- Validation frequency: Every 5 epochs (aligned with checkpoint frequency)
- Drift threshold: 0.2 (if val_score < train_score - 0.2, trigger warning)
- Mitigation: Increase EMA decay from 0.99 to 0.995 (slower updates)
- Best model selection: Keep checkpoint with highest validation answer quality

#### Monitoring for Circular Dependency Issues

Track these metrics continuously:
1. **Reward Drift**: Gap between training and validation rewards
2. **Evaluation Consistency**: Same inputs should receive similar scores over time
3. **Score Inflation**: Average scores increasing without performance gains
4. **Agent Divergence**: Cypher and Orchestrator rewards moving in opposite directions

Warning signs requiring intervention:
- Validation performance decreasing while training rewards increase
- Orchestrator giving increasingly high scores to same outputs
- Cypher Generator reward increasing but answer quality flat
- High variance in evaluation scores for similar trajectories

---

### Curriculum Stages

#### Stage Definitions

**Easy Stage**:
- Maximum 2 hops in knowledge graph
- Maximum 3 query steps
- Target success rate: 70%
- Expected trajectory length: 1-2 steps
- Expected subgraph size: 10-50 nodes

**Medium Stage**:
- Maximum 3 hops in knowledge graph
- Maximum 4 query steps
- Target success rate: 50%
- Expected trajectory length: 2-3 steps
- Expected subgraph size: 50-200 nodes

**Hard Stage**:
- Maximum 5 hops in knowledge graph
- Maximum 5 query steps
- Target success rate: 40%
- Expected trajectory length: 3-5 steps
- Expected subgraph size: 200+ nodes

#### Progression Rules

**Advance to Next Stage**: When success rate exceeds target + 0.1 for 100 consecutive episodes

**Regress to Previous Stage**: When success rate falls below target - 0.2 for 100 consecutive episodes

#### Stage-Specific Adaptations
- Each stage trains both agents with the same paradigm
- Only difference: curriculum constraints in Orchestrator question generation
- Experience buffer accumulates across all stages (patterns learned in Easy stage help in Hard stage)

---

### Training Loop (One Epoch)

#### Initialization (Once at Training Start)
- Create trainable Orchestrator for question generation and synthesis
- Create EMA Orchestrator copy for stable evaluation
- Initialize reward tracker with running statistics
- Load fixed validation set for drift detection

#### Per-Epoch Process

**Step 1: Question Generation**
Trainable Orchestrator generates 512 training questions appropriate for current difficulty stage, avoiding problematic regions identified in experience buffer, ensuring diversity from recent questions.

**Step 2: Rollout Collection**
For each question:
- Cypher Generator explores knowledge graph (up to 5 steps)
- EMA Orchestrator evaluates data quality of retrieved information
- Trainable Orchestrator synthesizes answer from data
- EMA Orchestrator evaluates answer quality

**Step 3: Reward Computation**
Calculate rewards for both agents based on multiple quality dimensions. Normalize rewards using running statistics to prevent drift.

**Step 4: Dataset Registration**
Register collected trajectories and rewards with the rllm DatasetRegistry for PPO training.

**Step 5: Cypher Generator Training**
Train Cypher Generator with PPO for one epoch using collected trajectories and computed rewards. This happens every epoch.

**Step 6: Orchestrator Training (Conditional)**
Train Orchestrator with PPO for one epoch, but only if the current training phase and epoch number indicate an update should occur. After training, update EMA evaluator with slow exponential moving average.

**Step 7: Experience Buffer Update**
- Extract good patterns from high-reward episodes (reward > 0.7)
- Extract bad data regions from low data quality episodes (quality < 0.4)
- Extract semantic ambiguities from high doubt episodes (doubt > 0.6)

**Critical Thresholds**:
- High reward: 0.7 (episodes above this contribute good patterns)
- Low data quality: 0.4 (episodes below this contribute bad region warnings)
- High doubt: 0.6 (episodes above this trigger semantic ambiguity investigation)
- Semantic confidence: 0.7 (minimum confidence to store semantic issue)
- Pattern capacity: 100 patterns max (25 per type)
- Pattern relevance: Top 5 most relevant patterns retrieved per query

**Step 8: Validation Check (Every 5 Epochs)**
Evaluate both agents on fixed validation set. Compare validation metrics to training metrics to detect reward inflation or evaluation drift. Adjust EMA decay rate if issues detected.

**Step 9: Curriculum Progression**
Check if success rate warrants advancing to harder stage or regressing to easier stage based on progression rules.

**Step 10: Checkpointing (Every 5 Epochs)**
Save model checkpoints, experience buffer state, and training metrics. Keep best model based on validation performance.

**Checkpoint Strategy**:
- Save frequency: Every 5 epochs (aligned with validation)
- Keep best model: Highest validation answer quality score
- Keep last N checkpoints: 3 most recent (for recovery)
- Checkpoint contents:
  - Cypher Generator model weights
  - Orchestrator (trainable) model weights
  - Orchestrator (EMA evaluator) model weights
  - Experience buffer state (all patterns)
  - Reward tracker statistics
  - Current curriculum stage
  - Training metrics history

---

## Key Design Principles

### 1. Explicit vs Implicit Rules
- **Prompt (Explicit)**: Syntax rules, format requirements, scope constraints, regions to avoid
- **Reward (Implicit)**: Quality preferences, speed preferences, efficiency preferences, data quality preferences

The agent learns implicit preferences through reward signals while following explicit constraints in prompts.

### 2. State in Prompt
- Question, history, schema, and learned rules all included in prompt
- State is the observation that guides agent behavior
- Strict token budget management (2,400 tokens max for 14B model)

### 3. Scope Constraints
- Orchestrator question generation has explicit scope (allowed node/edge types)
- Bad data regions from experience buffer enforce scope
- Prevents out-of-scope questions that would confuse training

### 4. Two-Stage Orchestrator Evaluation
- Stage 1: Data Quality (evaluates trajectory and retrieved data)
- Stage 2: Answer Quality (evaluates final synthesized answer)
- Both feed into Cypher Generator reward for rich feedback

### 5. Different Rewards for Same Rollout
- Cypher Generator: Focuses on data quality, trajectory quality, correctness, efficiency, speed
- Orchestrator: Focuses on answer quality, data utilization, scope adherence
- Aligned on final answer quality but different intermediate objectives

### 6. Circular Dependency Mitigation
- EMA evaluator provides stable reward signal
- Asymmetric update frequencies prevent oscillation
- Phased training (warm-up → alternating → joint)
- Reward normalization prevents drift
- Validation set anchoring detects inflation

### 7. Data Quality Feedback Loop
- Low-quality data regions identified by Orchestrator
- Stored in experience buffer with context
- Injected into prompts as "avoid" rules
- Cypher Generator learns to avoid bad regions
- Creates positive feedback loop for data quality

### 8. Contextual Answers per Database
- Schema filtering adapts to available node/edge types
- Scope constraints based on database characteristics
- Experience buffer learns database-specific patterns
- System adapts to different knowledge graph schemas

### 9. Three-Stage Curriculum
- Easy/Medium/Hard based on trajectory length and subgraph complexity
- Same training paradigm for all stages
- Progressive difficulty through curriculum constraints
- Prevents overwhelming agent with complexity too early

---

## Expected Outcomes

### After Easy Stage (10 epochs, ~1 week)
- Success rate exceeding 80% (answer quality > 0.7)
- Data quality exceeding 0.8 (clean, relevant data)
- Average execution time under 300ms
- Average trajectory length: 1-2 steps
- Bad regions identified: 5-10 patterns
- Semantic ambiguities discovered: 1-2 patterns

### After Medium Stage (15 epochs, ~1 week)
- Success rate exceeding 60%
- Data quality exceeding 0.7
- Average execution time under 500ms
- Average trajectory length: 2-3 steps
- Bad regions identified: 15-20 patterns
- Semantic ambiguities discovered: 3-5 patterns

### After Hard Stage (20 epochs, ~1 week)
- Success rate exceeding 50%
- Data quality exceeding 0.6
- Average execution time under 800ms
- Average trajectory length: 3-5 steps
- Bad regions identified: 25-30 patterns
- Semantic ambiguities discovered: 5-8 patterns

### Final System Capabilities
- Answers complex biomedical questions accurately
- Generates efficient queries (< 500ms average)
- Maintains high data quality (avoids confusing/bad regions)
- Self-aware (accurate self-evaluation without external judge)
- Continuously learning (experience buffer with good and bad patterns)
- Database-adaptive (contextual answers based on available data)
- Semantic awareness (recognizes and handles ambiguous edge definitions)

---

## Implementation Timeline

### Week 1: Core Infrastructure (Days 1-5)
- Day 1-2: Environment implementation and Cypher execution testing
- Day 3-4: Cypher Generator agent with basic prompt design
- Day 5: Basic Orchestrator (synthesis and answer evaluation only)

### Week 2: Reward System (Days 6-11)
- Day 6-7: Reward functions for both agents
- Day 8: Simple experience buffer (good patterns only)
- Day 9-10: Training loop integration with rllm framework
- Day 11: Integration testing with mini training run

### Week 3: Advanced Features (Days 12-17)
- Day 12-13: Data quality evaluator role for Orchestrator
- Day 14-15: Question generator role for Orchestrator
- Day 16-17: Bad region extraction in experience buffer

### Week 4: Semantic Ambiguity Discovery (Days 18-23)
- Day 18-19: Doubt level computation in data quality evaluation
- Day 20-21: Semantic ambiguity extraction and storage
- Day 22-23: Full system testing with all components

### Week 5: Training & Iteration (Days 24-28)
- Day 24-28: Easy stage training and debugging
- Monitor metrics, adjust hyperparameters, refine prompts

**Total Estimated Time**: 4-5 weeks from implementation start to trained models on Easy stage, then 2-3 additional weeks for Medium and Hard stages.

---

## Summary of Key Innovations

### 1. Self-Contained Evaluation
No external judge required. The Orchestrator provides all evaluation signals, making the system fully autonomous.

### 2. Two-Stage Data and Answer Evaluation
Separating data quality evaluation from answer quality evaluation provides richer feedback and enables learning about data retrieval strategies independently from answer synthesis.

### 3. Experience Buffer with Bad Regions
Not just learning what works, but also learning what doesn't work. Bad data regions and semantic ambiguities are explicitly tracked and avoided.

### 4. Semantic Ambiguity Discovery
The system discovers that knowledge graph edge definitions differ from common understanding through experience, not through manual annotation. This is a form of meta-learning about the data source.

### 5. Circular Dependency Mitigation
Comprehensive strategy using EMA evaluation, asymmetric updates, phased training, reward normalization, and validation anchoring prevents the agents from gaming each other.

### 6. Database-Adaptive Design
Schema filtering and scope constraints allow the system to adapt to different knowledge graphs without retraining from scratch.

### 7. Curriculum Learning with Automatic Progression
The system automatically advances or regresses through difficulty stages based on performance, ensuring optimal challenge level.

### 8. Multi-Role Single Model
The Orchestrator plays four distinct roles (question generation, data evaluation, answer synthesis, answer evaluation) using a single model with different prompts, reducing computational overhead.

---

## Potential Challenges and Mitigations

### Challenge 1: Computational Cost
Training two 14B models with PPO on multi-step trajectories is computationally expensive.

**Mitigation**:
- Asymmetric update frequencies reduce Orchestrator training cost
- Efficient prompt design minimizes inference cost
- Curriculum learning focuses compute on appropriate difficulty level

### Challenge 2: Reward Engineering
Getting reward weights and penalties right requires iteration.

**Mitigation**:
- Start with reasonable defaults based on similar systems
- Monitor component-wise rewards to identify imbalances
- Adjust weights between curriculum stages if needed

### Challenge 3: Evaluation Quality
Orchestrator's evaluation quality directly impacts training success.

**Mitigation**:
- Validate Orchestrator evaluations against human judgments on small labeled set
- Use EMA evaluator to maintain consistency
- Monitor evaluation drift with validation set

### Challenge 4: Experience Buffer Quality
Low-quality patterns in buffer could mislead agents.

**Mitigation**:
- Only store patterns from high-confidence episodes
- Remove least useful patterns when capacity reached
- Semantic ambiguities require high confidence threshold (> 0.7)

### Challenge 5: Semantic Ambiguity False Positives
System might incorrectly identify semantic ambiguities.

**Mitigation**:
- Require multiple observations before high confidence
- Store evidence with each semantic issue for manual review
- Confidence scores increase gradually with repeated observations

---

## Success Criteria

### Technical Metrics
- Final success rate > 50% on Hard stage questions
- Average query execution time < 500ms
- Data quality score > 0.6 consistently
- Experience buffer contains 25-30 useful patterns
- Semantic ambiguities identified with > 0.8 confidence

### Qualitative Metrics
- Generated questions are diverse and answerable
- Retrieved data is relevant to questions asked
- Synthesized answers are clear and accurate
- System avoids known bad data regions
- Semantic ambiguities are handled appropriately

### Research Contributions
- Demonstrate self-contained multi-agent RL for knowledge graph reasoning
- Show semantic ambiguity discovery through experience
- Validate circular dependency mitigation strategies
- Prove curriculum learning effectiveness for complex reasoning tasks

---

## Future Extensions

### Short-term (Next 3-6 months)
- Extend to other knowledge graphs beyond Pankbase
- Increase model size to 32B for improved reasoning
- Add human-in-the-loop for semantic ambiguity validation
- Implement active learning for question selection

### Medium-term (6-12 months)
- Multi-hop reasoning with intermediate verification
- Incorporate external knowledge sources (literature, databases)
- Transfer learning to new domains (chemistry, physics)
- Explainability mechanisms for query decisions

### Long-term (1-2 years)
- Fully autonomous knowledge graph exploration
- Automatic schema learning and adaptation
- Cross-database reasoning and integration
- Real-time learning from user interactions

---

---

## Critical Implementation Parameters

### Training Hyperparameters
- **Questions per epoch**: 512 (optimized for 6x H100 GPUs)
- **Max Cypher steps**: 5 queries per question
- **Checkpoint frequency**: Every 5 epochs (keeps best model based on validation performance)
- **Validation frequency**: Every 5 epochs
- **Total training epochs**: 45 (10 Easy + 15 Medium + 20 Hard)
- **Hardware**: 6x H100 GPUs with distributed training via Ray

### EMA and Stability
- **EMA decay**: 0.99 (adjustable to 0.995)
- **Reward normalization window**: 100 episodes
- **Reward clip range**: [-10, 10]
- **Drift detection threshold**: 0.2

### Experience Buffer
- **Max patterns**: 100 (25 per type)
- **High reward threshold**: 0.7
- **Low quality threshold**: 0.4
- **High doubt threshold**: 0.6
- **Semantic confidence threshold**: 0.6 (lower threshold to catch more potential issues)
- **Top-k retrieval**: 5 patterns

### Phased Training Schedule
- **Phase 1 (Warm-up)**: Epochs 1-5, freeze Orchestrator
- **Phase 2 (Alternating)**: Epochs 6-20, update Orchestrator every 3 epochs
- **Phase 3 (Joint)**: Epochs 21+, update Orchestrator every 1-2 epochs

### Curriculum Progression
- **Easy → Medium**: Success rate > 0.8 for 100 episodes
- **Medium → Hard**: Success rate > 0.6 for 100 episodes
- **Regression**: Success rate < target - 0.2 for 100 episodes

---

## Implementation Checklist

### Phase 1: Core Infrastructure (Week 1)
- [ ] Neo4j executor with timeout and error handling
- [ ] Graph Reasoning Environment (inherits MultiTurnEnvironment)
- [ ] Cypher Generator Agent (inherits BaseAgent)
- [ ] Basic Orchestrator (synthesis + answer eval only)
- [ ] Integration test with rllm framework

### Phase 2: Reward System (Week 2)
- [ ] Cypher reward function (returns RewardOutput)
- [ ] Orchestrator reward functions (generation + synthesis)
- [ ] Experience buffer (good patterns only initially)
- [ ] Dataset registration with rllm
- [ ] Basic training loop with AgentTrainer

### Phase 3: Advanced Features (Week 3)
- [ ] Data quality evaluator role
- [ ] Question generator role
- [ ] Bad region extraction
- [ ] Prompt builder with token budgets
- [ ] Schema filtering utilities

### Phase 4: Stability Mechanisms (Week 4)
- [ ] EMA evaluator implementation
- [ ] Phased training schedule
- [ ] Reward normalization
- [ ] Validation set anchoring
- [ ] Semantic ambiguity extraction
- [ ] Checkpoint manager

### Phase 5: Testing & Launch (Week 5)
- [ ] Unit tests for all components
- [ ] Integration tests
- [ ] Configuration files
- [ ] Launch scripts
- [ ] Monitoring and logging

---

## Key Files to Implement

### Critical Path (Must Implement First)
1. `environments/neo4j_executor.py` - Database interface
2. `environments/graph_reasoning_env.py` - rllm environment
3. `agents/cypher_generator_agent.py` - rllm agent
4. `agents/orchestrator_agent.py` - rllm agent
5. `rewards/cypher_reward.py` - Reward function
6. `rewards/orchestrator_reward.py` - Reward functions
7. `training/train_collaborative_system.py` - Main orchestration

### Supporting Components (Implement Second)
8. `agents/experience_buffer.py` - Pattern storage
9. `utils/prompt_builder.py` - Dynamic prompts
10. `utils/training_stability.py` - EMA and normalization
11. `utils/data_quality_evaluator.py` - Quality scoring
12. `training/validation.py` - Validation utilities
13. `training/checkpoint_manager.py` - Checkpoint handling

### Configuration and Scripts (Implement Last)
14. `config/ppo_collaborative.yaml` - PPO hyperparameters
15. `config/curriculum_config.yaml` - Stage definitions
16. `scripts/launch_training.sh` - Training script
17. `tests/*` - Unit and integration tests

---

## Conclusion

This implementation plan describes a sophisticated multi-agent reinforcement learning system for knowledge graph reasoning. The key innovations—self-contained evaluation, semantic ambiguity discovery, and circular dependency mitigation—address fundamental challenges in training collaborative agents. The phased approach with curriculum learning provides a practical path from simple to complex reasoning tasks. With careful implementation and monitoring, this system has the potential to achieve high-quality biomedical question answering while continuously learning and adapting to the knowledge graph structure.

**For detailed code examples, reward formulas, and rllm integration specifics, see IMPLEMENTATION_PLAN.md and FILE_STRUCTURE.md.**

