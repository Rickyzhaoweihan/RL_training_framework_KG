# 🧭 Navigation Guide

**Quick reference for finding what you need in the reorganized folder structure**

## 🎯 Common Tasks

### Starting Fresh? Read This First
1. **Main Overview**: [`README.md`](README.md)
2. **Conceptual Understanding**: [`docs/planning/IMPLEMENTATION_OVERVIEW.md`](docs/planning/IMPLEMENTATION_OVERVIEW.md)
3. **Detailed Plan**: [`docs/planning/IMPLEMENTATION_PLAN.md`](docs/planning/IMPLEMENTATION_PLAN.md)

### Working on RL Implementation?
1. **Implementation Guide**: [`rl_implementation/README.md`](rl_implementation/README.md)
2. **File Structure**: [`docs/planning/FILE_STRUCTURE.md`](docs/planning/FILE_STRUCTURE.md)
3. **Start Coding**: `rl_implementation/environments/neo4j_executor.py` (first file to implement)

### Running SFT Training?
1. **SFT Overview**: [`sft_training/README.md`](sft_training/README.md)
2. **Quick Start**: [`docs/sft/QUICKSTART_SFT.md`](docs/sft/QUICKSTART_SFT.md)
3. **Training Script**: [`sft_training/train/train_simple_h100.sh`](sft_training/train/train_simple_h100.sh)

### Need Training Data?
- **Original Questions**: `data/raw/queries_with_nl_final.json` (6,002 pairs)
- **Processed SFT Data**: `data/processed/sft_data/`
- **Synthetic Data**: `data/raw/synthetic_NL.json`

### Looking for Documentation?
- **RL Planning**: `docs/planning/` (4 files)
- **SFT Docs**: `docs/sft/` (12 files)
- **Legacy Docs**: `docs/legacy/instruction_md/` (archived)

## 📂 Directory Quick Reference

```
├── 📖 README.md                    ← START HERE
│
├── 📚 docs/                        ← All documentation
│   ├── planning/                   ← RL implementation plans
│   ├── sft/                        ← SFT training docs
│   └── legacy/                     ← Old docs (archived)
│
├── 💾 data/                        ← All data files
│   ├── raw/                        ← Original data (JSON)
│   └── processed/                  ← Processed data (Parquet)
│
├── 🤖 models/                      ← Model checkpoints
│   ├── qwen2.5-14b/                ← Orchestrator
│   └── qwen2.5-coder-14b/          ← Cypher Generator
│
├── 🎓 sft_training/                ← SFT training (DONE ✅)
│   ├── prepare_data/               ← Data prep scripts
│   ├── train/                      ← Training scripts
│   └── test/                       ← Test scripts
│
├── 🚀 rl_implementation/           ← RL training (TODO 🔨)
│   ├── agents/                     ← Agent classes
│   ├── environments/               ← Environment classes
│   ├── rewards/                    ← Reward functions
│   ├── training/                   ← Training loops
│   └── utils/                      ← Helper functions
│
├── 📦 legacy/                      ← Old code (archived)
├── 📜 scripts/                     ← Utility scripts
├── 📊 outputs/                     ← Training outputs
└── 📝 logs/                        ← Log files
```

## 🔍 Find Specific Information

### Understanding the System

| What | Where |
|------|-------|
| High-level concept | `docs/planning/IMPLEMENTATION_OVERVIEW.md` |
| Detailed implementation | `docs/planning/IMPLEMENTATION_PLAN.md` |
| File organization | `docs/planning/FILE_STRUCTURE.md` |
| Original brainstorm | `docs/planning/plan.md` |

### Implementation Details

| Component | Where |
|-----------|-------|
| Cypher Generator Agent | `rl_implementation/agents/cypher_generator_agent.py` (to implement) |
| Orchestrator Agent | `rl_implementation/agents/orchestrator_agent.py` (to implement) |
| Graph Environment | `rl_implementation/environments/graph_reasoning_env.py` (to implement) |
| Reward Functions | `rl_implementation/rewards/` (to implement) |
| Training Loop | `rl_implementation/training/train_collaborative_system.py` (to implement) |

### Configuration

| Config Type | Where |
|-------------|-------|
| PPO Config | `rl_implementation/config/ppo_collaborative.yaml` (to create) |
| Neo4j Config | `rl_implementation/config/neo4j_config.yaml` (to create) |
| Curriculum Config | `rl_implementation/config/curriculum_config.yaml` (to create) |

### Training & Testing

| Task | Where |
|------|-------|
| Prepare SFT data | `sft_training/prepare_data/prepare_text2cypher_sft_data.py` |
| Train SFT model | `sft_training/train/train_simple_h100.sh` |
| Test SFT model | `sft_training/test/test_sft_model.py` |
| Submit SLURM job | `scripts/sbatch/submit_sft_h100.sbatch` |

### Troubleshooting

| Issue | Where |
|-------|-------|
| SFT training issues | `docs/sft/SFT_TRAINING_FIX.md` |
| OOM errors | `docs/sft/OOM_FIX_SUMMARY.md` |
| Meta device errors | `docs/sft/FINAL_FIX_META_DEVICE.md` |
| General SFT workflow | `docs/sft/SFT_WORKFLOW.md` |

## 🚀 Implementation Workflow

### Phase 0: Setup (✅ DONE)
- [x] Data preparation
- [x] SFT training
- [x] Folder reorganization

### Phase 1: Core Infrastructure (Week 1)
**Start here**: `rl_implementation/environments/`

1. Implement `neo4j_executor.py`
2. Implement `graph_reasoning_env.py`
3. Implement basic `cypher_generator_agent.py`
4. Implement basic `orchestrator_agent.py`

### Phase 2: Reward System (Week 2)
**Start here**: `rl_implementation/rewards/`

1. Implement `cypher_reward.py`
2. Implement `orchestrator_reward.py`
3. Implement `experience_buffer.py`
4. Create training scripts

### Phase 3: Advanced Features (Week 3)
**Start here**: `rl_implementation/utils/`

1. Implement data quality evaluator
2. Add question generation to Orchestrator
3. Expand experience buffer
4. Build prompt utilities

### Phase 4: Stability (Week 4)
**Start here**: `rl_implementation/training/`

1. Implement EMA evaluator
2. Add phased training
3. Add validation
4. Implement checkpoint manager

## 📊 File Counts

- **Documentation**: 42 files
- **SFT Training**: 21 scripts
- **RL Implementation**: 7 placeholders (ready to implement)
- **Legacy**: 126 archived files
- **Scripts**: 6 utilities

## 🔗 Key Links

### Essential Reading (in order)
1. [`README.md`](README.md) - Project overview
2. [`docs/planning/IMPLEMENTATION_OVERVIEW.md`](docs/planning/IMPLEMENTATION_OVERVIEW.md) - Conceptual design
3. [`docs/planning/IMPLEMENTATION_PLAN.md`](docs/planning/IMPLEMENTATION_PLAN.md) - Detailed implementation
4. [`rl_implementation/README.md`](rl_implementation/README.md) - Implementation guide

### Quick Actions
- **Start RL Implementation**: `rl_implementation/README.md` → Phase 1
- **Run SFT Training**: `sft_training/README.md` → Quick Start
- **Submit Training Job**: `scripts/sbatch/submit_sft_h100.sbatch`
- **Test SFT Model**: `sft_training/test/test_sft_model.py`

### Reference
- **File Structure**: [`docs/planning/FILE_STRUCTURE.md`](docs/planning/FILE_STRUCTURE.md)
- **Reorganization Summary**: [`FOLDER_REORGANIZATION.md`](FOLDER_REORGANIZATION.md)
- **rllm Integration**: See "rllm Framework Integration" in `FILE_STRUCTURE.md`

## 💡 Tips

1. **Lost?** Start with `README.md` in any directory
2. **Need details?** Check `docs/planning/IMPLEMENTATION_PLAN.md`
3. **Ready to code?** Follow `rl_implementation/README.md`
4. **Looking for old code?** Check `legacy/`
5. **Need documentation?** Everything is in `docs/`

## 🎓 Learning Path

### For New Contributors
1. Read `README.md` (5 min)
2. Read `docs/planning/IMPLEMENTATION_OVERVIEW.md` (20 min)
3. Skim `docs/planning/FILE_STRUCTURE.md` (10 min)
4. Start implementing from `rl_implementation/README.md`

### For Experienced Contributors
1. Skim `README.md` (2 min)
2. Jump to `docs/planning/IMPLEMENTATION_PLAN.md` (reference)
3. Start coding in `rl_implementation/`

### For Reviewers
1. Check `docs/planning/IMPLEMENTATION_OVERVIEW.md` (design)
2. Review `docs/planning/FILE_STRUCTURE.md` (architecture)
3. Inspect code in `rl_implementation/` (implementation)

---

**Need help?** Check the README in any directory for context-specific guidance.

**Ready to implement?** → [`rl_implementation/README.md`](rl_implementation/README.md) → Phase 1 → Start coding! 🚀

