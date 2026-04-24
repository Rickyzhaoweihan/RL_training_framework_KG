# PanKLLM RL Post-Training

Collaborative Multi-Agent Text2Cypher RL Training for Biomedical Knowledge Graph Reasoning

## Project Overview

This project implements a sophisticated multi-agent reinforcement learning system for answering biomedical questions using the Pankbase knowledge graph. The system consists of two collaborative agents:

1. **Cypher Generator**: Navigates the knowledge graph by generating multi-step Cypher queries
2. **Orchestrator**: Generates training questions, evaluates data quality, synthesizes answers, and evaluates answer quality

## Project Status

- ✅ **Phase 0: Setup** - Completed
  - Data preparation (6,002 question-Cypher pairs)
  - Model selection (Qwen2.5-Coder-14B, Qwen2.5-14B)
  - SFT training (85-90% syntax accuracy)

- 🚧 **Phase 1-4: RL Implementation** - In Progress
  - See `docs/planning/` for detailed implementation plans

## Quick Navigation

### 📚 Documentation
- **Planning Documents**: `docs/planning/`
  - [IMPLEMENTATION_OVERVIEW.md](docs/planning/IMPLEMENTATION_OVERVIEW.md) - High-level conceptual overview
  - [IMPLEMENTATION_PLAN.md](docs/planning/IMPLEMENTATION_PLAN.md) - Detailed implementation with code examples
  - [FILE_STRUCTURE.md](docs/planning/FILE_STRUCTURE.md) - Complete file organization and rllm integration

- **SFT Training**: `docs/sft/`
  - [SFT_WORKFLOW.md](docs/sft/SFT_WORKFLOW.md) - SFT training workflow
  - [QUICKSTART_SFT.md](docs/sft/QUICKSTART_SFT.md) - Quick start guide

### 💾 Data
- **Raw Data**: `data/raw/`
  - `queries_with_nl_final.json` - 6,002 question-Cypher pairs
  - `synthetic_NL.json` - Synthetic natural language questions

- **Processed Data**: `data/processed/`
  - `sft_data/` - Prepared SFT training data

### 🤖 Models
- **Base Models**: `models/`
  - `qwen2.5-14b/` - Orchestrator base model
  - `qwen2.5-coder-14b/` - Cypher Generator base model
  - `base_model/` - Legacy base model

### 🎓 SFT Training
- **Data Preparation**: `sft_training/prepare_data/`
- **Training Scripts**: `sft_training/train/`
- **Test Scripts**: `sft_training/test/`

### 🚀 RL Implementation (To Be Implemented)
- **Agents**: `rl_implementation/agents/`
- **Environments**: `rl_implementation/environments/`
- **Rewards**: `rl_implementation/rewards/`
- **Training**: `rl_implementation/training/`
- **Utilities**: `rl_implementation/utils/`
- **Configuration**: `rl_implementation/config/`

### 📜 Scripts
- **SBATCH Scripts**: `scripts/sbatch/` - Slurm job submission scripts
- **Utility Scripts**: `scripts/` - Helper scripts

### 📦 Legacy Code
- **Old Implementations**: `legacy/` - Experimental and deprecated code

## Hardware Requirements

- **Training**: 6x H100 GPUs (80GB each)
- **Inference**: 1x H100 GPU or equivalent

## Key Features

1. **Self-Contained Evaluation**: No external judge required
2. **Semantic Ambiguity Discovery**: Learns edge definition inconsistencies through experience
3. **Circular Dependency Mitigation**: EMA evaluator, phased training, reward normalization
4. **Curriculum Learning**: Easy → Medium → Hard progression
5. **Experience Buffer**: Learns both good patterns and bad data regions

## Getting Started

### 1. SFT Training (Completed)
See `docs/sft/QUICKSTART_SFT.md` for SFT training instructions.

### 2. RL Training (Next Steps)
Follow the implementation plan in `docs/planning/IMPLEMENTATION_PLAN.md`.

**Implementation Timeline**: 4-5 weeks
- Week 1: Core Infrastructure
- Week 2: Reward System
- Week 3: Advanced Features
- Week 4: Stability Mechanisms
- Week 5: Testing & Launch

## Dependencies

```bash
pip install -r requirements.txt
```

Key dependencies:
- `rllm` - RL training framework
- `transformers` - Model loading
- `torch` - Deep learning
- `neo4j` - Knowledge graph database
- `vllm` - Fast inference

## Contact & Support

For questions or issues, please refer to the documentation in `docs/` or check the implementation plans.

## License

[Add license information]

---

**Last Updated**: 2024-11-27
**Status**: Phase 0 Complete, Phase 1-4 In Progress

