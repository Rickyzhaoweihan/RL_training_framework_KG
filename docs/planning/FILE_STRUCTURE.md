# PanKLLM RL Post-Training - Complete File Structure

## Integration with rllm Framework

**This project is built on top of the `rllm` framework**, which provides:
- ✅ **Base Classes**: `BaseAgent`, `MultiTurnEnvironment`, `BaseEnv`
- ✅ **Reward Types**: `RewardOutput`, `RewardInput` dataclasses
- ✅ **Training Infrastructure**: `AgentTrainer` with PPO via VERL
- ✅ **Dataset Management**: `Dataset` class and `DatasetRegistry`
- ✅ **Trajectory Tracking**: `Trajectory`, `Step`, `Action` dataclasses

**Key rllm Components Used**:
- `rllm.agents.agent.BaseAgent` - Base class for our agents
- `rllm.environments.base.multi_turn_env.MultiTurnEnvironment` - Base for graph reasoning env
- `rllm.rewards.reward_types.RewardOutput` - Standard reward output format
- `rllm.trainer.agent_trainer.AgentTrainer` - PPO training wrapper
- `rllm.data.Dataset` - Dataset management and registration

**Our Implementation Extends rllm**:
- Custom agents (Cypher Generator, Orchestrator) inherit from `BaseAgent`
- Custom environment (Graph Reasoning) inherits from `MultiTurnEnvironment`
- Custom reward functions return `RewardOutput` objects
- Training uses `AgentTrainer` with our custom agent/env classes

---

## Project Root: `examples/PanKLLM_RL_post-training/`

```
examples/PanKLLM_RL_post-training/
│
├── README.md                           # Project overview and quick start guide
├── IMPLEMENTATION_PLAN.md              # Detailed implementation plan with code examples
├── IMPLEMENTATION_OVERVIEW.md          # High-level conceptual overview (no code)
├── FILE_STRUCTURE.md                   # This file - complete project structure
│
├── config/                             # Configuration files
│   ├── ppo_collaborative.yaml          # PPO hyperparameters for both agents
│   ├── cypher_generator_config.yaml    # Cypher Generator specific config
│   ├── orchestrator_config.yaml        # Orchestrator specific config
│   ├── curriculum_config.yaml          # Curriculum stage definitions
│   ├── experience_buffer_config.yaml   # Experience buffer settings
│   └── neo4j_config.yaml              # Neo4j connection settings
│
├── agents/                             # Agent implementations
│   ├── __init__.py
│   ├── cypher_generator_agent.py       # Multi-step Cypher Generator agent
│   │   # Class: MultiStepCypherAgent(BaseAgent)  ← Inherits from rllm.agents.agent.BaseAgent
│   │   # Methods (from BaseAgent):
│   │   #   - reset() → None
│   │   #   - update_from_env(observation, reward, done, info) → None
│   │   #   - update_from_model(response) → Action
│   │   #   - @property chat_completions → list[dict]
│   │   #   - @property trajectory → Trajectory
│   │   # Custom Methods:
│   │   #   - __init__(model, tokenizer, config, experience_buffer)
│   │   #   - generate_query(state, learned_rules) → str
│   │   #   - should_stop(trajectory, data_summary) → bool
│   │   #   - format_prompt(state, schema, history, learned_rules) → str
│   │   #   - parse_action(output) → str | "DONE"
│   │
│   ├── orchestrator_agent.py           # Four-role Orchestrator agent
│   │   # Class: OrchestratorAgent(BaseAgent)  ← Inherits from rllm.agents.agent.BaseAgent
│   │   # Methods (from BaseAgent):
│   │   #   - reset() → None
│   │   #   - update_from_env(observation, reward, done, info) → None
│   │   #   - update_from_model(response) → Action
│   │   #   - @property chat_completions → list[dict]
│   │   #   - @property trajectory → Trajectory
│   │   # Custom Methods:
│   │   #   - __init__(model, tokenizer, config, experience_buffer)
│   │   #   - generate_question(schema, difficulty, scope_constraints, recent_questions) → str
│   │   #   - evaluate_data_quality(question, trajectory, known_semantic_issues) → dict
│   │   #   - synthesize_answer(question, trajectory, data_quality_feedback) → str
│   │   #   - evaluate_answer_quality(question, answer, retrieved_data) → dict
│   │   #   - _format_question_prompt(...) → str
│   │   #   - _format_data_eval_prompt(...) → str
│   │   #   - _format_synthesis_prompt(...) → str
│   │   #   - _format_answer_eval_prompt(...) → str
│   │
│   └── experience_buffer.py            # Experience buffer for learned patterns
│       # Class: ExperienceBuffer (standalone, not from rllm)
│       # Methods:
│       #   - __init__(max_patterns=100)
│       #   - extract_good_patterns(high_reward_episodes)
│       #   - extract_bad_data_regions(low_quality_episodes)
│       #   - extract_semantic_ambiguities(high_doubt_episodes)
│       #   - get_relevant_patterns(question, top_k=5)
│       #   - get_semantic_issues_for_prompt(question, top_k=3)
│       #   - get_scope_constraints()
│       #   - _extract_context(question)
│       #   - _add_or_update_pattern(pattern)
│       #   - _remove_least_useful_pattern()
│       #   - save(filepath)
│       #   - load(filepath)
│
├── environments/                       # Environment implementations
│   ├── __init__.py
│   ├── graph_reasoning_env.py          # Main environment for Cypher execution
│   │   # Class: GraphReasoningEnvironment(MultiTurnEnvironment)  ← Inherits from rllm.environments.base.multi_turn_env.MultiTurnEnvironment
│   │   # Methods (from MultiTurnEnvironment):
│   │   #   - reset() → tuple[dict, dict]
│   │   #   - step(action) → tuple[dict, float, bool, dict]
│   │   #   - get_reward_and_next_obs(task, action) → tuple[float, dict]  [ABSTRACT - must implement]
│   │   # Custom Methods:
│   │   #   - __init__(neo4j_config, schema, max_steps=5)
│   │   #   - _execute_cypher(query) → dict
│   │   #   - _format_observation(query, result, turn) → dict
│   │   #   - _summarize_data(result) → str
│   │   #   - @staticmethod from_dict(config_dict) → GraphReasoningEnvironment
│   │
│   └── neo4j_executor.py              # Neo4j query execution wrapper
│       # Class: Neo4jExecutor
│       # Methods:
│       #   - __init__(endpoint, auth)
│       #   - execute_query(cypher_query, timeout_ms=5000)
│       #   - validate_syntax(cypher_query)
│       #   - get_execution_stats(result)
│       #   - close()
│
├── rewards/                            # Reward function implementations
│   ├── __init__.py
│   ├── cypher_reward.py               # Cypher Generator reward function
│   │   # Function: cypher_generator_reward_fn(task_info: dict, action: str) → RewardOutput
│   │   # Returns: rllm.rewards.reward_types.RewardOutput(reward, metadata, is_correct)
│   │   # Signature matches rllm reward function interface
│   │   # Helper functions:
│   │   #   - compute_answer_quality_component(task_info)
│   │   #   - compute_data_quality_component(task_info)
│   │   #   - compute_trajectory_quality_component(task_info)
│   │   #   - compute_cypher_correctness_component(trajectory)
│   │   #   - compute_efficiency_component(trajectory)
│   │   #   - compute_time_component(trajectory)
│   │   #   - compute_penalties(task_info)
│   │
│   ├── orchestrator_reward.py         # Orchestrator reward functions
│   │   # Function: orchestrator_generation_reward_fn(task_info: dict, action: str) → RewardOutput
│   │   # Function: orchestrator_synthesis_reward_fn(task_info: dict, action: str) → RewardOutput
│   │   # Returns: rllm.rewards.reward_types.RewardOutput(reward, metadata, is_correct)
│   │   # Signature matches rllm reward function interface
│   │   # Helper functions:
│   │   #   - compute_answerability(task_info)
│   │   #   - compute_difficulty_appropriateness(success_rate, target)
│   │   #   - compute_diversity_score(question, recent_questions)
│   │   #   - compute_scope_adherence(question, scope_constraints)
│   │   #   - compute_data_utilization(answer, trajectory)
│   │
│   └── reward_utils.py                # Shared reward utilities
│       # Functions:
│       #   - normalize_reward(reward, mean, std)
│       #   - clip_reward(reward, min_val=-10, max_val=10)
│       #   - compute_running_stats(rewards, window=100)
│
├── utils/                              # Utility functions
│   ├── __init__.py
│   ├── prompt_builder.py              # Dynamic prompt construction
│   │   # Class: PromptBuilder
│   │   # Methods:
│   │   #   - build_cypher_prompt(question, schema, history, learned_rules, step)
│   │   #   - build_question_gen_prompt(schema, difficulty, scope, recent_questions)
│   │   #   - build_data_eval_prompt(question, trajectory, known_issues)
│   │   #   - build_synthesis_prompt(question, trajectory, data_quality)
│   │   #   - build_answer_eval_prompt(question, answer)
│   │   #   - _filter_schema(schema, question, max_tokens)
│   │   #   - _compress_history(history, max_tokens)
│   │   #   - _format_learned_rules(rules, max_tokens)
│   │
│   ├── schema_utils.py                # Schema filtering and processing
│   │   # Functions:
│   │   #   - load_schema(schema_file)
│   │   #   - filter_schema_by_question(schema, question, max_tokens)
│   │   #   - extract_relevant_node_types(question, schema)
│   │   #   - extract_relevant_edge_types(question, schema)
│   │   #   - generate_scope_constraints(schema, bad_regions)
│   │   #   - format_schema_for_prompt(schema, max_tokens)
│   │
│   ├── data_quality_evaluator.py      # Data quality evaluation utilities
│   │   # Functions:
│   │   #   - compute_relevance_score(question, data)
│   │   #   - compute_completeness_score(data, expected_fields)
│   │   #   - compute_consistency_score(data)
│   │   #   - detect_problematic_regions(trajectory, data_quality)
│   │   #   - detect_semantic_ambiguities(question, data, evidence)
│   │   #   - compute_doubt_level(relevance, completeness, consistency)
│   │
│   ├── data_utilization.py            # Data utilization scoring
│   │   # Functions:
│   │   #   - compute_data_utilization(answer, trajectory)
│   │   #   - extract_entities_from_answer(answer)
│   │   #   - extract_entities_from_trajectory(trajectory)
│   │   #   - compute_coverage(answer_entities, data_entities)
│   │   #   - compute_precision(answer_entities, data_entities)
│   │
│   ├── training_stability.py          # Circular dependency mitigation
│   │   # Class: RunningStats
│   │   # Methods:
│   │   #   - __init__(window=100)
│   │   #   - update(values, agent_name)
│   │   #   - normalize(values, agent_name)
│   │   #   - get_stats(agent_name)
│   │   #
│   │   # Functions:
│   │   #   - update_ema_model(ema_model, train_model, decay=0.99)
│   │   #   - should_update_orchestrator(epoch, current_stage)
│   │   #   - get_training_phase(epoch)
│   │   #   - detect_reward_drift(train_metrics, val_metrics, threshold=0.2)
│   │   #   - adjust_ema_decay(current_decay, drift_detected)
│   │
│   ├── cypher_validator.py            # Cypher syntax validation
│   │   # Functions:
│   │   #   - validate_cypher(query)
│   │   #   - check_relationship_variables(query)
│   │   #   - check_where_clause(query)
│   │   #   - check_return_format(query)
│   │   #   - compute_syntax_score(query)
│   │
│   ├── metrics_utils.py               # Logging and visualization
│   │   # Class: MetricsLogger
│   │   # Methods:
│   │   #   - __init__(log_dir)
│   │   #   - log_epoch_metrics(epoch, metrics)
│   │   #   - log_validation_metrics(epoch, val_metrics)
│   │   #   - log_experience_buffer_stats(epoch, buffer)
│   │   #   - plot_training_curves(metrics_history)
│   │   #   - plot_reward_components(reward_breakdown)
│   │   #   - plot_train_vs_val(train_metrics, val_metrics)
│   │   #   - save_metrics(filepath)
│   │
│   └── curriculum_utils.py            # Curriculum learning utilities
│       # Functions:
│       #   - check_curriculum_progression(success_rate, current_stage, target)
│       #   - advance_stage(current_stage)
│       #   - regress_stage(current_stage)
│       #   - get_stage_config(stage_name)
│       #   - compute_success_rate(trajectories, threshold=0.7)
│
├── training/                           # Training scripts
│   ├── __init__.py
│   ├── train_collaborative_system.py  # Main training orchestration script
│   │   # Main training loop with:
│   │   #   - EMA evaluator initialization
│   │   #   - Phased training schedule
│   │   #   - Reward normalization
│   │   #   - Validation anchoring
│   │   #   - Experience buffer updates
│   │   #   - Curriculum progression
│   │   #   - Checkpointing
│   │   # Uses: rllm.data.Dataset and rllm.trainer.agent_trainer.AgentTrainer
│   │
│   ├── train_cypher_rl.py            # Cypher Generator PPO training
│   │   # Functions:
│   │   #   - train_cypher_generator(dataset: Dataset, trainer: AgentTrainer, num_epochs)
│   │   #   - setup_cypher_trainer(model, config) → AgentTrainer
│   │   #   - register_cypher_dataset(trajectories, rewards) → Dataset
│   │   # Uses: rllm.trainer.agent_trainer.AgentTrainer for PPO training
│   │
│   ├── train_orchestrator_rl.py      # Orchestrator PPO training
│   │   # Functions:
│   │   #   - train_orchestrator(gen_dataset: Dataset, synth_dataset: Dataset, trainer: AgentTrainer, num_epochs)
│   │   #   - setup_orchestrator_trainer(model, config) → AgentTrainer
│   │   #   - register_orchestrator_datasets(questions, answers, rewards) → tuple[Dataset, Dataset]
│   │   # Uses: rllm.trainer.agent_trainer.AgentTrainer for PPO training
│   │
│   ├── validation.py                  # Validation utilities
│   │   # Functions:
│   │   #   - validate_on_fixed_set(cypher_gen, orchestrator, questions)
│   │   #   - load_validation_set(filepath, num_questions=100)
│   │   #   - compute_validation_metrics(results)
│   │   #   - compare_train_val_metrics(train_metrics, val_metrics)
│   │
│   └── checkpoint_manager.py          # Checkpoint saving/loading
│       # Class: CheckpointManager
│       # Methods:
│       #   - __init__(checkpoint_dir)
│       #   - save_checkpoint(epoch, cypher_gen, orch_train, orch_eval, exp_buffer, metrics)
│       #   - load_checkpoint(checkpoint_path)
│       #   - load_latest_checkpoint()
│       #   - list_checkpoints()
│       #   - cleanup_old_checkpoints(keep_last_n=5)
│
├── data/                               # Data files and preprocessing
│   ├── raw/
│   │   └── queries_with_nl_final.json  # Original 6,002 question-Cypher pairs
│   │
│   ├── processed/
│   │   ├── text2cypher_train.parquet   # Training set
│   │   ├── text2cypher_val.parquet     # Validation set
│   │   └── fixed_val_questions.json    # Fixed 100 questions for drift detection
│   │
│   ├── schema/
│   │   ├── pankbase_schema.json        # Complete KG schema
│   │   ├── node_types.json             # Node type definitions
│   │   └── edge_types.json             # Edge type definitions
│   │
│   └── preprocess_data.py             # Data preprocessing script
│       # Functions:
│       #   - load_raw_data(filepath)
│       #   - split_train_val(data, val_ratio=0.1)
│       #   - create_fixed_val_set(val_data, num_questions=100)
│       #   - save_to_parquet(data, filepath)
│
├── models/                             # Model directories (gitignored)
│   ├── qwen2.5-coder-14b/             # Cypher Generator base model
│   ├── qwen2.5-14b/                   # Orchestrator base model
│   └── sft_checkpoints/
│       └── text2cypher_sft/
│           └── checkpoint_epoch_3/     # SFT trained Cypher Generator
│
├── outputs/                            # Training outputs (gitignored)
│   ├── checkpoints/                   # Model checkpoints
│   │   ├── cypher_generator/
│   │   │   ├── epoch_001/
│   │   │   ├── epoch_002/
│   │   │   └── ...
│   │   └── orchestrator/
│   │       ├── epoch_001/
│   │       ├── epoch_002/
│   │       └── ...
│   │
│   ├── experience_buffers/            # Saved experience buffers
│   │   ├── epoch_001.pkl
│   │   ├── epoch_002.pkl
│   │   └── ...
│   │
│   ├── logs/                          # Training logs
│   │   ├── training.log
│   │   ├── validation.log
│   │   ├── metrics.json
│   │   └── tensorboard/
│   │
│   └── visualizations/                # Plots and figures
│       ├── training_curves.png
│       ├── reward_components.png
│       ├── train_vs_val.png
│       └── curriculum_progression.png
│
├── tests/                              # Unit tests
│   ├── __init__.py
│   ├── test_agents.py                 # Test agent implementations
│   ├── test_environment.py            # Test environment
│   ├── test_rewards.py                # Test reward functions
│   ├── test_experience_buffer.py      # Test experience buffer
│   ├── test_prompt_builder.py         # Test prompt construction
│   ├── test_training_stability.py     # Test stability mechanisms
│   └── test_integration.py            # Integration tests
│
├── scripts/                            # Utility scripts
│   ├── launch_training.sh             # Main training launch script
│   ├── resume_training.sh             # Resume from checkpoint
│   ├── run_validation.sh              # Run validation only
│   ├── analyze_experience_buffer.py   # Analyze learned patterns
│   ├── visualize_metrics.py           # Generate plots from logs
│   ├── export_model.py                # Export trained model
│   └── test_neo4j_connection.py       # Test Neo4j connectivity
│
├── notebooks/                          # Jupyter notebooks for analysis
│   ├── 01_data_exploration.ipynb      # Explore training data
│   ├── 02_schema_analysis.ipynb       # Analyze KG schema
│   ├── 03_sft_evaluation.ipynb        # Evaluate SFT model
│   ├── 04_reward_analysis.ipynb       # Analyze reward distributions
│   ├── 05_trajectory_visualization.ipynb  # Visualize query trajectories
│   └── 06_semantic_ambiguity_analysis.ipynb  # Analyze discovered ambiguities
│
├── docs/                               # Additional documentation
│   ├── API.md                         # API documentation
│   ├── TRAINING_GUIDE.md              # Step-by-step training guide
│   ├── TROUBLESHOOTING.md             # Common issues and solutions
│   ├── HYPERPARAMETERS.md             # Hyperparameter tuning guide
│   └── ARCHITECTURE.md                # System architecture details
│
├── requirements.txt                    # Python dependencies
├── setup.py                           # Package setup
├── .gitignore                         # Git ignore rules
└── LICENSE                            # License file
```

---

## Detailed File Descriptions

### Core Agent Files

#### `agents/cypher_generator_agent.py`
**Purpose**: Multi-step Cypher query generation agent  
**Key Classes**: `MultiStepCypherAgent(BaseAgent)`  
**Inherits From**: `rllm.agents.agent.BaseAgent`  
**Dependencies**: `prompt_builder.py`, `cypher_validator.py`, `experience_buffer.py`  
**Input**: Question, schema, history, learned rules  
**Output**: Cypher query or "DONE" signal  

**rllm Integration**:
- Implements `reset()` to initialize episode state
- Implements `update_from_env(observation, reward, done, info)` to process Neo4j results
- Implements `update_from_model(response)` to parse Cypher query from model output
- Implements `chat_completions` property to return conversation history for model
- Implements `trajectory` property to return trajectory for reward computation  

#### `agents/orchestrator_agent.py`
**Purpose**: Four-role orchestrator (question gen, data eval, synthesis, answer eval)  
**Key Classes**: `OrchestratorAgent(BaseAgent)`  
**Inherits From**: `rllm.agents.agent.BaseAgent`  
**Dependencies**: `prompt_builder.py`, `data_quality_evaluator.py`, `experience_buffer.py`  
**Input**: Varies by role (schema/trajectory/answer)  
**Output**: Questions, evaluations, or synthesized answers  

**rllm Integration**:
- Implements `reset()` to initialize episode state
- Implements `update_from_env(observation, reward, done, info)` to process feedback
- Implements `update_from_model(response)` to parse model output (question/answer/evaluation)
- Implements `chat_completions` property to return conversation history for model
- Implements `trajectory` property to return trajectory for reward computation
- Handles multiple roles through mode switching (generation/evaluation/synthesis)  

#### `agents/experience_buffer.py`
**Purpose**: Store and retrieve learned patterns  
**Key Classes**: `ExperienceBuffer`  
**Dependencies**: None (standalone)  
**Storage**: 5 pattern types (fast queries, high-yield, optimal stopping, bad regions, semantic ambiguities)  
**Persistence**: Pickle format  

---

### Environment Files

#### `environments/graph_reasoning_env.py`
**Purpose**: Execute Cypher queries and manage episode state  
**Key Classes**: `GraphReasoningEnvironment(MultiTurnEnvironment)`  
**Inherits From**: `rllm.environments.base.multi_turn_env.MultiTurnEnvironment`  
**Dependencies**: `neo4j_executor.py`  

**rllm Integration**:
- Inherits `reset()` and `step(action)` from MultiTurnEnvironment
- Implements `get_reward_and_next_obs(task, action)` (abstract method from MultiTurnEnvironment)
- Implements `from_dict(config_dict)` static method for instantiation from config
- Returns observations in format expected by agents
- Manages multi-turn interaction (up to 5 Cypher queries per question)
- Tracks trajectory for reward computation  

#### `environments/neo4j_executor.py`
**Purpose**: Wrapper for Neo4j query execution  
**Key Classes**: `Neo4jExecutor`  
**Dependencies**: `neo4j` library  
**Features**: Query execution, syntax validation, timeout handling  

---

### Reward Files

#### `rewards/cypher_reward.py`
**Purpose**: Compute rewards for Cypher Generator  
**Key Functions**: `cypher_generator_reward_fn(task_info, action)`  
**Components**: Answer quality (25%), data quality (25%), trajectory quality (20%), correctness (15%), efficiency (10%), speed (10%)  
**Penalties**: Step penalty, stopping penalty, data quality penalty, semantic ambiguity penalty  

#### `rewards/orchestrator_reward.py`
**Purpose**: Compute rewards for Orchestrator (both roles)  
**Key Functions**: `orchestrator_generation_reward_fn()`, `orchestrator_synthesis_reward_fn()`  
**Components**: Varies by role (answerability, difficulty, diversity, scope for generation; answer quality, data utilization for synthesis)  

---

### Utility Files

#### `utils/prompt_builder.py`
**Purpose**: Construct prompts within token budgets  
**Key Classes**: `PromptBuilder`  
**Features**: Schema filtering, history compression, learned rules formatting  
**Token Budgets**: Cypher (2,450), Orchestrator Gen (1,800), Data Eval (2,200), Synthesis (2,000), Answer Eval (1,500)  

#### `utils/training_stability.py`
**Purpose**: Circular dependency mitigation mechanisms  
**Key Classes**: `RunningStats`  
**Key Functions**: `update_ema_model()`, `should_update_orchestrator()`, `detect_reward_drift()`  
**Features**: EMA updates, phased training, reward normalization, drift detection  

#### `utils/data_quality_evaluator.py`
**Purpose**: Evaluate retrieved data quality  
**Key Functions**: `compute_relevance_score()`, `compute_completeness_score()`, `detect_semantic_ambiguities()`  
**Output**: Scores, problematic regions, semantic issues, doubt level  

---

### Training Files

#### `training/train_collaborative_system.py`
**Purpose**: Main training orchestration  
**Features**: 
- EMA evaluator initialization and updates
- Phased training schedule (warm-up → alternating → joint)
- Reward normalization with running statistics
- Validation set anchoring every 5 epochs
- Experience buffer updates
- Curriculum progression
- Checkpointing every 10 epochs

#### `training/train_cypher_rl.py`
**Purpose**: PPO training for Cypher Generator  
**Integration**: Uses `rllm.trainer.agent_trainer.AgentTrainer`  
**Dataset**: Trajectories with cypher rewards  

#### `training/train_orchestrator_rl.py`
**Purpose**: PPO training for Orchestrator  
**Integration**: Uses `rllm.trainer.agent_trainer.AgentTrainer`  
**Datasets**: Question generation dataset + answer synthesis dataset  

---

### Configuration Files

#### `config/ppo_collaborative.yaml`
```yaml
# PPO hyperparameters
learning_rate: 1e-5
batch_size: 32
num_epochs: 1
clip_range: 0.2
value_loss_coef: 0.5
entropy_coef: 0.01
max_grad_norm: 1.0
```

#### `config/curriculum_config.yaml`
```yaml
# Curriculum stage definitions
stages:
  easy:
    max_hops: 2
    max_steps: 3
    target_success_rate: 0.7
  medium:
    max_hops: 3
    max_steps: 4
    target_success_rate: 0.5
  hard:
    max_hops: 5
    max_steps: 5
    target_success_rate: 0.4
```

#### `config/experience_buffer_config.yaml`
```yaml
# Experience buffer settings
max_patterns: 100
patterns_per_type: 25
confidence_threshold: 0.7
relevance_weights:
  context_overlap: 0.4
  frequency: 0.3
  avg_reward: 0.3
```

---

## Implementation Priority Order

### Phase 1: Core Infrastructure (Week 1)
1. `environments/neo4j_executor.py`
2. `environments/graph_reasoning_env.py`
3. `agents/base_agent.py`
4. `agents/cypher_generator_agent.py` (basic version)
5. `agents/orchestrator_agent.py` (synthesis + answer eval only)

### Phase 2: Reward System (Week 2)
6. `rewards/cypher_reward.py`
7. `rewards/orchestrator_reward.py`
8. `agents/experience_buffer.py` (good patterns only)
9. `training/train_cypher_rl.py`
10. `training/train_orchestrator_rl.py`
11. `training/train_collaborative_system.py` (basic version)

### Phase 3: Advanced Features (Week 3)
12. `utils/data_quality_evaluator.py`
13. `agents/orchestrator_agent.py` (add data quality eval role)
14. `agents/orchestrator_agent.py` (add question gen role)
15. `agents/experience_buffer.py` (add bad regions)
16. `utils/prompt_builder.py`
17. `utils/schema_utils.py`

### Phase 4: Stability Mechanisms (Week 4)
18. `utils/training_stability.py`
19. `training/train_collaborative_system.py` (add EMA, phased training)
20. `training/validation.py`
21. `agents/experience_buffer.py` (add semantic ambiguities)
22. `utils/metrics_utils.py`
23. `training/checkpoint_manager.py`

### Phase 5: Testing & Polish (Week 5)
24. All test files in `tests/`
25. Configuration files in `config/`
26. Scripts in `scripts/`
27. Documentation in `docs/`

---

## Key Dependencies Between Files

```
cypher_generator_agent.py
  ├─ depends on: base_agent.py, prompt_builder.py, cypher_validator.py
  └─ used by: train_collaborative_system.py, train_cypher_rl.py

orchestrator_agent.py
  ├─ depends on: base_agent.py, prompt_builder.py, data_quality_evaluator.py
  └─ used by: train_collaborative_system.py, train_orchestrator_rl.py

experience_buffer.py
  ├─ depends on: (none - standalone)
  └─ used by: cypher_generator_agent.py, orchestrator_agent.py, train_collaborative_system.py

graph_reasoning_env.py
  ├─ depends on: neo4j_executor.py, rllm.environments.base.multi_turn_env
  └─ used by: train_collaborative_system.py

training_stability.py
  ├─ depends on: (none - standalone utilities)
  └─ used by: train_collaborative_system.py

train_collaborative_system.py
  ├─ depends on: ALL agent, environment, reward, and utility files
  └─ used by: launch_training.sh (entry point)
```

---

## Estimated Lines of Code per File

| File | Est. LOC | Complexity |
|------|----------|------------|
| `cypher_generator_agent.py` | 400-500 | High |
| `orchestrator_agent.py` | 600-700 | High |
| `experience_buffer.py` | 300-400 | Medium |
| `graph_reasoning_env.py` | 300-400 | Medium |
| `neo4j_executor.py` | 150-200 | Low |
| `cypher_reward.py` | 200-250 | Medium |
| `orchestrator_reward.py` | 200-250 | Medium |
| `prompt_builder.py` | 400-500 | Medium |
| `training_stability.py` | 200-250 | Medium |
| `data_quality_evaluator.py` | 250-300 | Medium |
| `train_collaborative_system.py` | 500-600 | High |
| `train_cypher_rl.py` | 150-200 | Low |
| `train_orchestrator_rl.py` | 150-200 | Low |
| **Total Core Files** | **~4,000-5,000** | - |

---

## Notes

1. **Modular Design**: Each file has clear responsibilities and minimal dependencies
2. **Testability**: Each component can be unit tested independently
3. **Configuration-Driven**: Hyperparameters and settings in YAML files, not hardcoded
4. **Extensibility**: Easy to add new pattern types, reward components, or agent roles
5. **Debugging**: Extensive logging and visualization utilities
6. **Production-Ready**: Checkpoint management, error handling, validation
7. **rllm Integration**: Properly extends rllm framework base classes and interfaces

This structure supports both development (clear separation of concerns) and deployment (easy to package and distribute).

---

## rllm Framework Integration Guide

### Overview

This project is built **on top of** the `rllm` framework, not as a standalone system. All custom components extend rllm's base classes and follow its interfaces.

### Key Integration Points

#### 1. Agent Integration (`rllm.agents.agent.BaseAgent`)

**What rllm Provides**:
- `BaseAgent` abstract class with standard interface
- `Trajectory`, `Step`, `Action` dataclasses for tracking agent state
- Integration with training loop via `chat_completions` property

**What We Implement**:
```
MultiStepCypherAgent(BaseAgent):
  - reset() → None
      # Initialize episode state, clear history
  
  - update_from_env(observation, reward, done, info) → None
      # Process Neo4j query results
      # Update internal state with execution metrics
      # Store in trajectory
  
  - update_from_model(response: str) → Action
      # Parse model output to extract Cypher query or DONE signal
      # Return Action object with parsed query
  
  - @property chat_completions → list[dict]
      # Return conversation history in OpenAI format
      # Used by training loop to generate next model response
  
  - @property trajectory → Trajectory
      # Return complete trajectory for reward computation
      # Includes all steps with observations and actions

OrchestratorAgent(BaseAgent):
  # Same interface as above, but handles 4 different roles
  # Mode switching: generation, data_eval, synthesis, answer_eval
```

#### 2. Environment Integration (`rllm.environments.base.multi_turn_env.MultiTurnEnvironment`)

**What rllm Provides**:
- `MultiTurnEnvironment` abstract class
- `reset()` and `step(action)` methods (implemented)
- Multi-turn interaction management
- Termination handling

**What We Implement**:
```
GraphReasoningEnvironment(MultiTurnEnvironment):
  - get_reward_and_next_obs(task: dict, action: str) → tuple[float, dict]
      # ABSTRACT METHOD - must implement
      # Execute Cypher query against Neo4j
      # Compute immediate reward (or defer to final reward)
      # Return next observation with query results
  
  - @staticmethod from_dict(config_dict: dict) → GraphReasoningEnvironment
      # Factory method for instantiation from config
      # Used by AgentTrainer to create environment instances
```

#### 3. Reward Integration (`rllm.rewards.reward_types.RewardOutput`)

**What rllm Provides**:
- `RewardOutput` dataclass with standard format
- `RewardInput` dataclass for input structure
- Integration with training loop

**What We Implement**:
```
def cypher_generator_reward_fn(task_info: dict, action: str) -> RewardOutput:
    # Compute multi-component reward
    # Return RewardOutput(reward=float, metadata=dict, is_correct=bool)

def orchestrator_generation_reward_fn(task_info: dict, action: str) -> RewardOutput:
    # Compute question generation reward
    # Return RewardOutput(reward=float, metadata=dict, is_correct=bool)

def orchestrator_synthesis_reward_fn(task_info: dict, action: str) -> RewardOutput:
    # Compute answer synthesis reward
    # Return RewardOutput(reward=float, metadata=dict, is_correct=bool)
```

#### 4. Training Integration (`rllm.trainer.agent_trainer.AgentTrainer`)

**What rllm Provides**:
- `AgentTrainer` class that wraps PPO training via VERL
- Dataset management and registration
- Configuration handling
- Ray-based distributed training

**What We Use**:
```python
from rllm.trainer.agent_trainer import AgentTrainer
from rllm.data import Dataset

# Create datasets
cypher_dataset = Dataset(
    data=[{'question': q, 'trajectory': t, 'reward': r} for ...],
    name='cypher_generator',
    split='train'
)

# Create trainer
cypher_trainer = AgentTrainer(
    agent_class=MultiStepCypherAgent,
    env_class=GraphReasoningEnvironment,
    agent_args={'model': model, 'tokenizer': tokenizer, ...},
    env_args={'neo4j_config': config, 'schema': schema, ...},
    config=ppo_config,
    train_dataset=cypher_dataset
)

# Train
cypher_trainer.train()
```

#### 5. Dataset Integration (`rllm.data.Dataset`)

**What rllm Provides**:
- `Dataset` class for managing training data
- `DatasetRegistry` for registering datasets
- Conversion to VERL format for training

**What We Use**:
```python
from rllm.data import Dataset

# Create dataset from trajectories
dataset = Dataset(
    data=[
        {
            'question': 'What genes interact with INS?',
            'cypher_trajectory': [...],
            'answer': '...',
            'reward': 0.85,
            'metadata': {...}
        },
        ...
    ],
    name='text2cypher_rl',
    split='train'
)

# Register for use in training
dataset.register()

# Get path for VERL
verl_path = dataset.get_verl_data_path()
```

### Integration Workflow

```
1. Define Custom Components:
   ├─ MultiStepCypherAgent(BaseAgent)
   ├─ OrchestratorAgent(BaseAgent)
   ├─ GraphReasoningEnvironment(MultiTurnEnvironment)
   ├─ cypher_generator_reward_fn() → RewardOutput
   └─ orchestrator_reward_fn() → RewardOutput

2. Create Datasets:
   ├─ Collect trajectories from rollouts
   ├─ Create Dataset objects
   └─ Register with DatasetRegistry

3. Initialize Trainers:
   ├─ AgentTrainer(agent_class, env_class, config, dataset)
   └─ Separate trainers for Cypher Generator and Orchestrator

4. Training Loop:
   ├─ Rollout: agent.chat_completions → model → agent.update_from_model → env.step
   ├─ Reward: reward_fn(task_info, action) → RewardOutput
   ├─ Update: AgentTrainer.train() → PPO update via VERL
   └─ Repeat

5. Checkpointing:
   ├─ Save agent state (model weights)
   ├─ Save environment state (if needed)
   └─ Save experience buffer (custom component)
```

### Configuration Files for rllm

Our YAML configs extend rllm's default configs:

```yaml
# config/ppo_collaborative.yaml
# Extends: rllm/trainer/config/ppo_trainer.yaml

actor_rollout_ref:
  rollout:
    name: vllm
    gpu_memory_utilization: 0.4
    tensor_parallel_size: 1

algorithm:
  kl_ctrl:
    kl_coef: 0.001
  adv_estimator:
    gamma: 0.99
    lam: 0.95
  
data:
  train_batch_size: 512
  max_prompt_length: 2048
  max_response_length: 512

trainer:
  total_epochs: 50
  save_freq: 10
```

### Custom Components (Not from rllm)

These are our own implementations:
- `ExperienceBuffer` - Pattern storage and retrieval
- `PromptBuilder` - Dynamic prompt construction
- `RunningStats` - Reward normalization
- `update_ema_model()` - EMA evaluator updates
- `Neo4jExecutor` - Database query execution
- All utility functions in `utils/`

### Benefits of rllm Integration

1. **Proven Training Infrastructure**: PPO via VERL is battle-tested
2. **Distributed Training**: Ray-based parallelization out of the box
3. **Standard Interfaces**: Easy to swap components or add new ones
4. **Configuration Management**: YAML-based config with overrides
5. **Dataset Management**: Automatic conversion to training format
6. **Logging and Monitoring**: Built-in TensorBoard integration
7. **Checkpoint Management**: Automatic saving and loading

### Potential Pitfalls to Avoid

1. **Don't bypass rllm interfaces**: Always use `BaseAgent`, `MultiTurnEnvironment`, etc.
2. **Match reward signatures**: `reward_fn(task_info: dict, action: str) → RewardOutput`
3. **Implement all abstract methods**: `get_reward_and_next_obs()`, `update_from_model()`, etc.
4. **Use `from_dict()` for environments**: Required by AgentTrainer
5. **Register datasets**: Must call `dataset.register()` before training
6. **Return correct types**: `chat_completions` must be `list[dict]`, not strings

---

## Summary

This project demonstrates how to extend the `rllm` framework for a complex multi-agent system with:
- Custom agents (Cypher Generator, Orchestrator)
- Custom environment (Graph Reasoning with Neo4j)
- Custom reward functions (multi-component rewards)
- Custom training orchestration (EMA evaluator, phased training)
- Custom experience buffer (pattern learning)

All while maintaining compatibility with rllm's training infrastructure and benefiting from its proven PPO implementation.

