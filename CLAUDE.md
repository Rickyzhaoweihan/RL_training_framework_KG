# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

PanKLLM RL Post-Training is a multi-agent reinforcement learning system for biomedical question answering via the Pankbase knowledge graph. Two Qwen2.5-14B models are trained collaboratively using GRPO (no critic) via the rllm framework:

- **CypherGeneratorAgent** (`Qwen2.5-Coder-14B`): Generates multi-step Cypher queries to explore the KG (up to 5 steps per episode)
- **OrchestratorAgent** (`Qwen2.5-14B`): Generates training questions, evaluates data quality, synthesizes answers, and evaluates answer quality — four roles in one class, switched via `set_mode()`

Both agents extend rllm's `BaseAgent`; the environment extends rllm's `MultiTurnEnvironment`. All RL implementation lives under `rl_implementation/`.

## Sibling Project: `PanKagent/`

Separate, self-contained multi-agent inference system (NOT used by RL training). Its own git repo, its own `CLAUDE.md`, its own deployment. Included here because the SFT-trained `cypher-writer` model serves both projects.

| Aspect | Summary |
|--------|---------|
| Purpose | Live PanKgraph T1D assistant — answers natural-language questions over Neo4j KG + PostgreSQL genomic table + ssGSEA REST + HIRN literature |
| Orchestrator | Anthropic Claude Sonnet (`claude-sonnet-4-6`) — test-time scaling with 5 Planner candidates picked by non-empty result count |
| Text-to-Cypher / Text-to-SQL | Local vLLM serving fine-tuned `cypher-writer` (port 8002) |
| Entry points | `python3 main.py` (REPL) • `python3 server.py` (FastAPI on 8080) |
| Neo4j | Local Bolt at `bolt://localhost:8687` (5.4M nodes, ADA schema) — different from RL project's AWS Lambda endpoint |
| Tests | `pytest PankBaseAgent/text_to_cypher/test_*.py` • `pytest hirn_publication_retrieval/tests/` |
| Schema in use | `PankBaseAgent/text_to_cypher/data/input/neo4j_schema_ada.json` (snv, OCR_peak, anatomical_structure, donor nodes) |

**Key relationships to this RL project:**
- `PanKagent/rl_implementation/` is a separate older RL tree (do not confuse with the active `rl_implementation/` at the project root)
- `PanKagent/PankBaseAgent/` is a newer refactor of what lives in this project's `legacy/PankBaseAgent/`
- The RL-trained checkpoints from this project can eventually replace the `cypher-writer` vLLM model PanKagent serves

For anything PanKagent-specific (agent orchestration, chain plans, HIRN retrieval, FormatAgent, streaming events, schema details), read `PanKagent/CLAUDE.md` — it's comprehensive.

## Key Paths

| Resource | Path |
|----------|------|
| Cypher Generator model | `models/qwen2.5-coder-14b/` |
| Orchestrator model | `models/qwen2.5-14b/` |
| KG schema (used by auto-fix) | `KGs/amazon_kg_schema.json` (legacy default: `legacy/PankBaseAgent/...`) |
| Training data (SFT parquet) | `data/processed/sft_data/` |
| Raw QA pairs (6,002 items) | `data/raw/queries_with_nl_final.json` |
| Validation questions | `data/processed/fixed_val_questions.json` |
| Checkpoints | `outputs/checkpoints/` |
| Neo4j API | AWS Lambda endpoint — see `.env` |

## Running Tests

All test scripts are run from the `rl_implementation/` directory:

```bash
cd rl_implementation/

# Smoke test — no Neo4j required
python quick_test.py

# Agent unit tests
python test_cypher_agent.py
python test_orchestrator_agent.py

# Reward function tests
python test_rewards.py

# Full environment integration (requires live Neo4j API)
python test_environment.py

# pytest suite (hints, prompt integration)
pytest tests/
```

## Training

### DDP Stage 1 (Recommended)

5 vLLM servers on GPUs 0–4, DDP training on GPUs 5–7:

```bash
# Via SLURM
sbatch rl_implementation/ddp_training/scripts/slurm/submit_full_pipeline.sbatch

# Manually
export ORCHESTRATOR_MODEL=models/qwen2.5-14b
export CYPHER_MODEL=models/qwen2.5-coder-14b

# Start vLLM servers (GPUs 0–4)
bash rl_implementation/ddp_training/scripts/start_vllm_servers.sh $ORCHESTRATOR_MODEL $CYPHER_MODEL

# Run training (GPUs 5–7)
CUDA_VISIBLE_DEVICES=5,6,7 python -m rl_implementation.ddp_training.train_stage1 \
    --config rl_implementation/ddp_training/config/stage1_config.yaml

# Stop servers
bash rl_implementation/ddp_training/scripts/stop_vllm_servers.sh
```

### Collect Rollouts / Train from Rollouts

```bash
python rl_implementation/ddp_training/scripts/collect_rollouts.py
python rl_implementation/ddp_training/scripts/train_cypher_from_rollouts.py
python rl_implementation/ddp_training/scripts/train_orchestrator_from_rollouts.py
```

### VERL-based Alternative

```bash
bash scripts/launch_training.sh
# Or directly:
python -m rl_implementation.training.train_collaborative_system \
    --config rl_implementation/config/ppo_collaborative.yaml
```

### SFT (Pre-training, already completed)

```bash
cd sft_training/
bash train/train_standalone_h100.sh       # 1-GPU H100
bash train/train_standalone_h100_3gpu.sh  # 3-GPU H100
```

## Architecture

### Agent–Environment Loop

1. `GraphReasoningEnvironment.reset()` → returns `{question, turn, history}`
2. `CypherGeneratorAgent.update_from_env()` → builds token-budgeted prompt (2450 tokens total)
3. vLLM generates response
4. `CypherGeneratorAgent.update_from_model()` → parses Cypher via `_parse_cypher_from_response()`, applies `auto_fix_cypher()`
5. `GraphReasoningEnvironment.get_reward_and_next_obs()` → executes Cypher via `Neo4jExecutor` (HTTP POST to AWS Lambda), returns next observation
6. Repeat until agent outputs `DONE` or `max_steps=5`
7. `cypher_generator_reward_fn()` computes final episode reward; step rewards are always `0.0`

### Orchestrator: Four Roles

`OrchestratorAgent` switches between roles via `set_mode()`. Each role has its own prompt budget and reward breakdown:

| Role | `set_mode()` arg | Prompt budget | Reward breakdown |
|------|-----------------|---------------|-----------------|
| Question generator | `generation` | 1,800 tokens | Answerability 40%, difficulty 30%, diversity 20%, scope 10% |
| Data quality evaluator | `data_eval` | 2,200 tokens | Feeds into Cypher reward (not self-trained) |
| Answer synthesizer | `synthesis` | 2,000 tokens | Answer quality 70%, data utilization 30% |
| Answer quality evaluator | `answer_eval` | 1,500 tokens | Feeds into Cypher reward (not self-trained) |

The **data evaluator** and **answer evaluator** roles are frozen via an EMA copy of the Orchestrator during training (see Training Stability below). Only the **generation** and **synthesis** roles are directly trained with PPO.

### Reward Components (`rl_implementation/rewards/cypher_reward.py`)

**Cypher Generator reward:**

| Component | Weight |
|-----------|--------|
| Answer quality (Orchestrator eval) | 25% |
| Data quality (Orchestrator eval) | 25% |
| Trajectory quality (Orchestrator eval) | 20% |
| Cypher correctness (syntax + execution) | 15% |
| Retrieval efficiency | 10% |
| Execution time | 10% |

Additional penalties for: too many steps, stopping too early/late, low-quality data, using semantically ambiguous edges without filtering.

### CypherGeneratorAgent Prompt Budget (2,450 tokens)

| Section | Tokens | Contents |
|---------|--------|----------|
| System rules | 200 | Syntax requirements: relationships need `[r:type]`, WHERE required, return format |
| Learned rules (ExperienceBuffer) | 200 | Top 3 good patterns + top 2 warnings from experience |
| Schema (filtered) | 600 | Only node/edge types relevant to current question |
| History (compressed) | 1,200 | Last 2 steps full detail; older steps summarized |
| Question + instructions | 250 | Current task and scope reminders |

History uses inline indicators: ⚡ <100ms, ○ <500ms, △ <1000ms, ✗ >1000ms; ✓ good data, ✗ poor data; ⚠️ semantic ambiguity.

### Training Stability (Circular Dependency Mitigation)

Circular dependency risk: Orchestrator evaluates Cypher → feeds reward → updates Cypher → changes retrieved data → Orchestrator sees different data → evaluation may drift. Five mitigations:

1. **EMA Evaluator** — A slow-moving copy of the Orchestrator (decay=0.99) is used for all evaluation roles. Only the generation and synthesis roles are trained directly. Update formula: `ema_param = 0.99 × ema_param + 0.01 × train_param`.

2. **Phased Training Schedule**:
   - **Phase 1 (Epochs 1–5, warm-up)**: Orchestrator frozen; only Cypher Generator trains
   - **Phase 2 (Epochs 6–20, alternating)**: Cypher every epoch, Orchestrator every 3 epochs
   - **Phase 3 (Epochs 21+, joint)**: Cypher every epoch, Orchestrator every 1–2 epochs

3. **Reward Normalization** — Running mean/std over a 100-episode window; rewards clipped to [-10, 10].

4. **Validation Anchoring** — Fixed 100-question validation set evaluated every 5 epochs. If `val_score < train_score - 0.2`, EMA decay increases to 0.995 (slower evaluator updates).

5. **Experience Buffer** — Successful patterns and bad data regions accumulated across episodes inform future prompts, creating a positive feedback loop rather than circular dependency.

### Curriculum Learning

Three stages with automatic progression based on a 100-episode rolling success rate:

| Stage | Max hops | Max steps | Target success | Advance when | Regress when |
|-------|----------|-----------|---------------|-------------|-------------|
| Easy | 2 | 3 | 70% | >80% for 100 eps | <50% for 100 eps |
| Medium | 3 | 4 | 50% | >60% for 100 eps | <30% for 100 eps |
| Hard | 5 | 5 | 40% | — | <20% for 100 eps |

Total training plan: 45 epochs (10 Easy + 15 Medium + 20 Hard), 512 questions/epoch, checkpoints every 5 epochs.

### Experience Buffer (Design Intent — Currently a Stub)

`experience_buffer.py` is fully implemented as a stub (all methods return empty). The intended design stores up to 100 patterns (25 per type):

- **Fast/high-yield/optimal-stopping patterns** from episodes with reward > 0.7
- **Bad data regions** from episodes with data quality < 0.4 (node/edge combos to avoid)
- **Semantic ambiguities** from episodes with Orchestrator doubt level > 0.6

Semantic ambiguity discovery is a key design goal: the system learns that certain KG edge definitions differ from common biological understanding through experience (e.g., `[:regulates]` includes indirect associations). Once stored with confidence ≥ 0.6, warnings appear in the Cypher Generator's prompt.

### DDP GPU Layout

| GPU(s) | Role | Port |
|--------|------|------|
| 0 | Orchestrator — question generation | 8001 |
| 1 | Orchestrator — data evaluation | 8002 |
| 2 | Orchestrator — answer synthesis | 8003 |
| 3 | Orchestrator — answer evaluation | 8004 |
| 4 | Cypher Generator (inference only) | 8005 |
| 5–7 | Cypher Generator (DDP training) | — |

### Key Module Map

| File | Purpose |
|------|---------|
| `rl_implementation/agents/cypher_generator_agent.py` | Main query-generation agent |
| `rl_implementation/agents/orchestrator_agent.py` | Multi-role orchestrator |
| `rl_implementation/agents/experience_buffer.py` | Pattern storage (stub — returns empty) |
| `rl_implementation/utils/prompt_builder.py` | Token-budgeted prompt construction |
| `rl_implementation/utils/orchestrator_prompt_builder.py` | Orchestrator prompt construction |
| `rl_implementation/utils/cypher_auto_fix.py` | Rule-based Cypher correction (no LLM) |
| `rl_implementation/utils/data_quality_evaluator.py` | JSON parsers for Orchestrator eval output |
| `rl_implementation/environments/graph_reasoning_env.py` | MultiTurnEnvironment wrapping Neo4j |
| `rl_implementation/environments/neo4j_executor.py` | HTTP client for Pankbase Neo4j API |
| `rl_implementation/rewards/cypher_reward.py` | 6-component reward function |
| `rl_implementation/rewards/orchestrator_reward.py` | Orchestrator reward functions |
| `rl_implementation/ddp_training/train_stage1.py` | Main DDP training loop |
| `rl_implementation/ddp_training/inference_engine.py` | HTTP client for vLLM servers |
| `rl_implementation/ddp_training/rollout_collector.py` | Trajectory collection logic |
| `rl_implementation/ddp_training/ppo_updater.py` | GRPO advantage estimation + PPO loss |

## Important Details

- `cypher_auto_fix.py` caches schema and entity samples globally (`_cached_schema`, `_cached_entity_samples`). Default paths point to the legacy `PankBaseAgent` directory.
- `_parse_cypher_from_response()` always returns a single clean query or `"DONE"` — never raw model text. Returning garbage corrupts the history.
- `ExperienceBuffer` is a stub — `get_relevant_patterns()`, `get_semantic_issues_for_prompt()`, and `get_scope_constraints()` all return empty lists/dicts.
- `GraphReasoningEnvironment.from_dict()` is required by rllm's `AgentTrainer` for instantiation from config.
- Training config uses `adv_estimator: grpo`, `lora_rank: 32`, `lora_alpha: 64`.
- Environment variables: copy `.env.example` to `.env` and fill in `CLAUDE_API_KEY` and `OPENAI_API_KEY`.
- Hardware target: 6× H100 GPUs (80 GB each).

## Dependencies

```bash
pip install -r requirements.txt
```

Core: `rllm`, `torch`, `transformers`, `vllm`, `neo4j`, `anthropic`, `openai`, `python-dotenv`.
