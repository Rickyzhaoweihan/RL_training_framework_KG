# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is the RL post-training implementation for **PanKLLM** — a multi-agent reinforcement learning system for biomedical knowledge graph (KG) reasoning using Cypher queries against the Pankbase Neo4j database. Two Qwen2.5-14B models are trained collaboratively:

- **Cypher Generator** (`Qwen2.5-Coder-14B`): Generates multi-step Cypher queries to explore the KG
- **Orchestrator** (`Qwen2.5-14B`): Evaluates data quality, synthesizes answers, and generates training questions

Both agents extend rllm's `BaseAgent` and the environment extends `MultiTurnEnvironment`. Training uses GRPO (no critic) via VERL/PPO infrastructure.

## Key Paths

- **Models**: `/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/models/`
  - `qwen2.5-coder-14b` — Cypher Generator base
  - `qwen2.5-14b` — Orchestrator base
- **Schema**: `../legacy/PankBaseAgent/text_to_cypher/data/input/kg_schema.json` (default in `cypher_auto_fix.py`)
- **Neo4j API**: `https://nzi5e9mb0f.execute-api.us-east-1.amazonaws.com/production/pankgraph-neo4j` (AWS Lambda)
- **Training data**: `/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/data/processed/sft_data/`
- **Checkpoints**: `/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/outputs/checkpoints`

## Running Tests

```bash
# Quick agent smoke test (no Neo4j required)
python quick_test.py

# Full agent test suite
python test_cypher_agent.py

# Orchestrator agent test
python test_orchestrator_agent.py

# Reward function tests
python test_rewards.py

# Environment integration test (requires Neo4j API)
python test_environment.py

# Unit tests
pytest tests/
```

## Training

### DDP Stage 1 (Recommended — External vLLM Servers)

The main pipeline: 5 vLLM servers on GPUs 0–4, DDP training on GPUs 5–7.

```bash
# SLURM (recommended)
sbatch ddp_training/scripts/slurm/submit_full_pipeline.sbatch

# Or manually
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
export ORCHESTRATOR_MODEL=models/qwen2.5-14b
export CYPHER_MODEL=models/qwen2.5-coder-14b

# Start vLLM servers (GPUs 0-4)
bash rl_implementation/ddp_training/scripts/start_vllm_servers.sh $ORCHESTRATOR_MODEL $CYPHER_MODEL

# Run training (GPUs 5-7)
CUDA_VISIBLE_DEVICES=5,6,7 python -m rl_implementation.ddp_training.train_stage1 \
    --config rl_implementation/ddp_training/config/stage1_config.yaml

# Stop servers when done
bash rl_implementation/ddp_training/scripts/stop_vllm_servers.sh
```

### Collect Rollouts Only

```bash
python ddp_training/scripts/collect_rollouts.py
```

### Train from Collected Rollouts

```bash
python ddp_training/scripts/train_cypher_from_rollouts.py
python ddp_training/scripts/train_orchestrator_from_rollouts.py
```

### VERL-based Training (Alternative)

Uses `config/ppo_collaborative.yaml`:
```bash
python training/train_collaborative_system.py --config config/ppo_collaborative.yaml
```

## Architecture

### Agent–Environment Loop

1. `GraphReasoningEnvironment.reset()` → returns `{question, turn, history}`
2. `CypherGeneratorAgent.update_from_env()` → builds token-budgeted prompt (2450 tokens total)
3. vLLM generates response
4. `CypherGeneratorAgent.update_from_model()` → parses Cypher from response, applies `auto_fix_cypher()`
5. `GraphReasoningEnvironment.get_reward_and_next_obs()` → executes query via `Neo4jExecutor` (HTTP POST to AWS Lambda), returns next observation
6. Repeat up to `max_steps=5` or until agent outputs `DONE`
7. `cypher_generator_reward_fn()` computes multi-component reward (answer quality 25% + data quality 25% + trajectory quality 20% + cypher correctness 15% + efficiency 10% + time 10%, minus penalties)

### OrchestratorAgent Modes

`OrchestratorAgent` is a single class that switches between four roles via `set_mode()`:
- `generation` — generates training questions based on curriculum constraints
- `data_eval` — evaluates Cypher trajectory data quality (returns JSON scores)
- `synthesis` — synthesizes natural language answers from KG data
- `answer_eval` — evaluates final answer quality (returns JSON scores)

### DDP Training Architecture (GPU Layout)

| GPU(s) | Component | Port |
|--------|-----------|------|
| 0 | Orchestrator - Question gen | 8001 |
| 1 | Orchestrator - Data eval | 8002 |
| 2 | Orchestrator - Synthesis | 8003 |
| 3 | Orchestrator - Answer eval | 8004 |
| 4 | Cypher Generator (inference) | 8005 |
| 5–7 | Cypher Generator (DDP training) | — |

### Prompt Budget (CypherGeneratorAgent)

Total 2450 tokens:
- System rules: 200 tokens
- Learned rules (ExperienceBuffer): 200 tokens
- Schema (filtered to relevant types): 600 tokens
- History (compressed, last 2 steps detailed): 1200 tokens
- Question + instructions: 250 tokens

### Key Modules

| File | Purpose |
|------|---------|
| `agents/cypher_generator_agent.py` | Main Cypher query generation agent |
| `agents/orchestrator_agent.py` | Multi-role orchestrator agent |
| `agents/experience_buffer.py` | Pattern storage for learned rules (stub) |
| `utils/prompt_builder.py` | Token-budgeted prompt construction for Cypher agent |
| `utils/orchestrator_prompt_builder.py` | Prompt construction for Orchestrator |
| `utils/cypher_auto_fix.py` | Rule-based Cypher query fixing (no LLM) |
| `utils/data_quality_evaluator.py` | JSON parsers for orchestrator eval outputs |
| `environments/graph_reasoning_env.py` | MultiTurnEnvironment wrapping Neo4j |
| `environments/neo4j_executor.py` | HTTP client for Pankbase Neo4j API |
| `rewards/cypher_reward.py` | 6-component reward function |
| `rewards/orchestrator_reward.py` | Orchestrator reward functions |
| `ddp_training/train_stage1.py` | Main DDP training loop |
| `ddp_training/inference_engine.py` | HTTP client for vLLM servers |
| `ddp_training/rollout_collector.py` | Trajectory collection logic |
| `ddp_training/ppo_updater.py` | GRPO advantage estimation + PPO loss |
| `ddp_training/fsdp_trainer.py` | FSDP alternative trainer |
| `config/ppo_collaborative.yaml` | VERL-based training config |

## Important Implementation Details

- `cypher_auto_fix.py` caches schema/entity samples globally (`_cached_schema`, `_cached_entity_samples`). Default paths point to `../legacy/PankBaseAgent/...`.
- `_parse_cypher_from_response()` in `CypherGeneratorAgent` always returns a single clean query or `"DONE"` — never raw model text. Returning garbage causes history corruption.
- Step rewards are always `0.0`; final reward is computed by `cypher_generator_reward_fn` after the episode completes.
- `ExperienceBuffer` is a stub — `get_relevant_patterns()`, `get_semantic_issues_for_prompt()`, and `get_scope_constraints()` return empty lists/dicts.
- `GraphReasoningEnvironment.from_dict()` is required by rllm's `AgentTrainer` for instantiation from config.
- Training config uses `adv_estimator: grpo` (no critic needed), `lora_rank: 32`, `lora_alpha: 64`.
- vLLM server ports: 8001–8004 for Orchestrator roles, 8005 for Cypher Generator inference.
