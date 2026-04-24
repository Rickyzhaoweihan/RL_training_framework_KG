# Collaborative Multi-Agent Text2Cypher RL Training Implementation Plan

## rllm Framework Integration

This implementation uses the **rllm framework** for RL training. All components follow rllm conventions:

### Core Framework Components Used

1. **Base Classes**:
   - `rllm.agents.agent.BaseAgent` - Base class for all agents
   - `rllm.environments.base.multi_turn_env.MultiTurnEnvironment` - Multi-turn environment base
   - `rllm.environments.base.single_turn_env.SingleTurnEnvironment` - Single-turn environment base

2. **Data Structures**:
   - `rllm.agents.agent.Trajectory` - Stores agent trajectory
   - `rllm.agents.agent.Step` - Individual step in trajectory
   - `rllm.agents.agent.Action` - Wrapped action for environment
   - `rllm.rewards.reward_types.RewardOutput` - Standardized reward output

3. **Training Infrastructure**:
   - `rllm.trainer.agent_trainer.AgentTrainer` - Main training orchestrator
   - `rllm.data.dataset.Dataset` - Dataset wrapper
   - `rllm.data.dataset.DatasetRegistry` - Dataset registration and loading

4. **Configuration**:
   - Uses Hydra with `pkg://rllm.trainer.config` for PPO/SFT configs
   - Config files: `ppo_trainer.yaml`, `sft_trainer.yaml`

### Key Interface Requirements

**Agents must implement**:
- `update_from_env(observation, reward, done, info, **kwargs)` - Process environment feedback
- `update_from_model(response: str, **kwargs) -> Action` - Process model output
- `reset()` - Reset for new episode
- `@property chat_completions` - Return conversation history
- `@property trajectory` - Return Trajectory object

**Environments must implement**:
- `reset() -> (observation, info)` - Initialize episode
- `step(action) -> (observation, reward, done, info)` - Execute action
- `from_dict(env_args: dict)` - Factory method for creation
- For MultiTurnEnvironment: `get_reward_and_next_obs(task, action) -> (reward, next_obs)`

**Reward functions must**:
- Signature: `reward_fn(task_info: dict, action: str) -> RewardOutput`
- Return `RewardOutput(reward=float, metadata=dict, is_correct=bool)`

---

## System Overview

This plan implements a **collaborative two-agent system** for knowledge graph question answering:

1. **Orchestrator Agent** - Multi-role coordinator that:
   - Generates training questions (tour guide for KG exploration)
   - Synthesizes final answers from retrieved data
   - Evaluates answer quality (self-critique)

2. **Cypher Generator Agent** - Autonomous KG navigator that:
   - Translates natural language questions to Cypher queries
   - Performs multi-step KG traversal (action space = Cypher queries)
   - Decides when exploration is complete

**Key Philosophy**: Both agents work together toward high-quality answers. They share similar (but not identical) reward signals based on end-to-end answer quality.

**Training Goal**: Expand the "answerable region" in query space - the set of questions the system can successfully answer using the knowledge base.

---

## Phase 0: Data Generation & Setup (Days 1-2) ✅ COMPLETED

### 0.1 SFT Data Preparation ✅

**Status**: Already completed using real data
- Source: `queries_with_nl_final.json` (6,002 real question-Cypher pairs)
- Processed: `sft_data/text2cypher_train.parquet` and `text2cypher_val.parquet`
- Quality: All queries validated and executable

### 0.2 Download Models ✅

**Location**: `models/`

Already downloaded:
- `qwen2.5-coder-14b/` - For Cypher Generator (14B params)
- `qwen2.5-14b/` - For Orchestrator and LLM Judge (14B params)

### 0.3 Setup vLLM Inference Server

**Location**: `scripts/start_judge_server.sh`

```bash
#!/bin/bash
# Start LLM Judge server for answer evaluation
python -m vllm.entrypoints.openai.api_server \
  --model /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/models/qwen2.5-14b \
  --served-model-name qwen-judge \
  --host 0.0.0.0 \
  --port 8001 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 8192 \
  --tensor-parallel-size 4
```

---

## Phase 1: SFT Pre-Training (Days 3-4) ✅ COMPLETED

### 1.1 Cypher Generator SFT ✅

**Status**: Completed
- Script: `train_sft_standalone.py`
- Training: 3 epochs on 4x L40S GPUs with FSDP + LoRA
- Output: `outputs/text2cypher_sft/checkpoint_epoch_3/`
- Performance: 85-90% Cypher syntax accuracy

### 1.2 Orchestrator SFT (Optional)

**Status**: Can use base Qwen2.5-14B-Instruct directly
- Alternative: Create SFT data for question generation + answer synthesis
- Decision: Start with base model, add SFT if needed

---

## Phase 2: Core Agent Implementation (Days 5-7)

### 2.1 Cypher Generator Agent (Multi-Step KG Navigator)

**Location**: `agents/cypher_generator_agent.py`

**Inherits from**: `rllm.agents.agent.BaseAgent`

Implement `MultiStepCypherAgent(BaseAgent)` following rllm framework conventions:

```python
from rllm.agents.agent import BaseAgent, Action, Step, Trajectory
import copy

class MultiStepCypherAgent(BaseAgent):
    """
    Autonomous knowledge graph navigator
    Action space: Cypher queries
    Multi-step reasoning: Self-decides when to stop (max 5 steps)
    Uses experience buffer to accumulate learned rules
    
    Follows rllm.agents.agent.BaseAgent interface
    """
    
    def __init__(self, schema, max_steps=5, experience_buffer_size=100):
        self.schema = schema
        self.max_steps = max_steps
        
        # rllm framework required attributes
        self._trajectory = Trajectory()
        self.messages = []  # For chat_completions property
        
        # Agent-specific state
        self.query_history = []
        self.result_history = []
        self.current_step = 0
        self.current_observation = None
        
        # Experience buffer for learned rules
        self.experience_buffer = ExperienceBuffer(max_size=experience_buffer_size)
        self.learned_rules = []
        
    def update_from_env(self, observation, reward: float, done: bool, info: dict, **kwargs):
        """
        Updates agent's internal state after environment step (rllm interface)
        
        Args:
            observation: Dict with 'question' and optionally 'previous_result'
            reward: Step-level reward (may be 0)
            done: Whether episode is complete
            info: Additional metadata from environment
        
        Turn 1: Schema + original question + learned rules
        Turn 2-5: Previous queries + results + cumulative context + learned rules
        """
        if done:
            return
        
        # Extract question from observation
        if isinstance(observation, dict):
            question = observation.get('question', '')
            prev_result = observation.get('previous_result')
        else:
            question = str(observation)
            prev_result = None
        
        # Get relevant learned rules for this question
        relevant_rules = self._get_relevant_rules(question)
        
        if self.current_step == 0:
            # Initial observation with learned rules
            formatted_observation = f"""You are a KG navigator. Generate Cypher queries to answer the question.

Schema: {self.schema}

{self._format_learned_rules(relevant_rules)}

Question: {question}

Generate the first Cypher query to start exploring:"""
        else:
            # Subsequent observations
            prev_query = self.query_history[-1]
            prev_result = self.result_history[-1]
            
            # Include execution time feedback
            exec_time = prev_result.get('execution_time_ms', 0)
            time_feedback = self._get_time_feedback(exec_time)
            
            formatted_observation = f"""Previous query: {prev_query}
Result: {prev_result.get('summary', prev_result)}
Execution time: {exec_time:.0f}ms {time_feedback}

{self._format_learned_rules(relevant_rules)}

Question: {question}

Continue exploration or output DONE if sufficient data retrieved:"""
        
        # Store for rllm framework
        self.current_observation = formatted_observation
        self.messages.append({"role": "user", "content": formatted_observation})
    
    def _get_time_feedback(self, exec_time_ms):
        """Provide feedback on execution time"""
        if exec_time_ms < 100:
            return "✓ Fast"
        elif exec_time_ms < 500:
            return "○ Acceptable"
        elif exec_time_ms < 1000:
            return "△ Slow - consider simplifying"
        else:
            return "✗ Very slow - simplify query"
    
    def _get_relevant_rules(self, question):
        """Retrieve relevant learned rules from experience buffer"""
        # Use semantic similarity or keyword matching
        return self.experience_buffer.get_relevant_rules(question, top_k=5)
    
    def _format_learned_rules(self, rules):
        """Format learned rules for prompt"""
        if not rules:
            return ""
        
        formatted = "Learned patterns from experience:\n"
        for i, rule in enumerate(rules, 1):
            formatted += f"{i}. {rule['pattern']}\n"
        
        return formatted
    
    def update_from_model(self, response: str, **kwargs) -> Action:
        """
        Updates agent's internal state based on model's response (rllm interface)
        
        Args:
            response: Raw model output string
            
        Returns:
            Action: Wrapped action for environment
        """
        # Store in messages for chat_completions
        self.messages.append({"role": "assistant", "content": response})
        
        # Check if agent decides to stop
        if 'DONE' in response.upper():
            self.is_complete = True
            action = "DONE"
        else:
            # Extract Cypher query
            action = self._extract_cypher(response)
            self.query_history.append(action)
            self.current_step += 1
        
        # Create Step for trajectory (rllm framework)
        new_step = Step(
            chat_completions=copy.deepcopy(self.chat_completions),
            action=action,
            model_response=response,
            observation=self.current_observation
        )
        self._trajectory.steps.append(new_step)
        
        return Action(action=action)
    
    def reset(self):
        """Reset agent state for new episode (rllm interface)"""
        self._trajectory = Trajectory()
        self.messages = []
        self.query_history = []
        self.result_history = []
        self.current_step = 0
        self.is_complete = False
        self.current_observation = None
    
    def should_stop(self):
        """Agent decides when exploration is complete"""
        return self.is_complete or self.current_step >= self.max_steps
    
    @property
    def chat_completions(self) -> list[dict[str, str]]:
        """Return conversation history for model interaction (rllm interface)"""
        return self.messages
    
    @property
    def trajectory(self) -> Trajectory:
        """Return trajectory object (rllm interface)"""
        return self._trajectory
    
    def _extract_cypher(self, response: str) -> str:
        """Extract Cypher query from model response"""
        # Remove markdown code blocks if present
        import re
        code_block_pattern = r'```(?:cypher)?\n?(.*?)\n?```'
        match = re.search(code_block_pattern, response, re.DOTALL)
        if match:
            return match.group(1).strip()
        return response.strip()
```

**Key Features**:
- Autonomous multi-step reasoning
- Self-decides when to stop (learns "DONE" signal)
- Tracks full exploration trajectory
- Action space: Cypher query strings

### 2.2 Orchestrator Agent (Question Generator + Answer Synthesizer + Evaluator)

**Location**: `agents/orchestrator_agent.py`

**Inherits from**: `rllm.agents.agent.BaseAgent`

Implement `OrchestratorAgent(BaseAgent)` following rllm framework conventions:

```python
from rllm.agents.agent import BaseAgent, Action, Step, Trajectory
import copy

class OrchestratorAgent(BaseAgent):
    """
    Multi-role coordinator agent with three capabilities:
    1. Question Generation (training time - tour guide)
    2. Answer Synthesis (always)
    3. Answer Evaluation (always - self-critique)
    
    Follows rllm.agents.agent.BaseAgent interface
    """
    
    def __init__(self, schema, mode='synthesis'):
        self.schema = schema
        self.mode = mode  # 'generation', 'synthesis', or 'evaluation'
        
        # rllm framework required attributes
        self._trajectory = Trajectory()
        self.messages = []
        self.current_observation = None
        
    # ============ Role 1: Question Generator (Tour Guide) ============
    
    def generate_question(self, difficulty='medium', focus_area=None):
        """
        Generate exploratory questions for training
        Acts as "tour guide" to help Cypher Generator learn the database
        """
        prompt = f"""You are a tour guide for a biomedical knowledge graph.
Generate a natural language question that can be answered using this database.

Schema: {self.schema}

Difficulty: {difficulty}
Focus area: {focus_area or 'any'}

Requirements:
- Question should be answerable using the available node/edge types
- {difficulty} difficulty means:
  - easy: 1-2 hop traversals, simple filters
  - medium: 2-3 hops, multiple filters, some aggregation
  - hard: 3+ hops, complex filters, aggregation, multiple entity types

Generate one question:"""
        
        return prompt
    
    def update_from_env_generation(self, observation):
        """Format observation for question generation"""
        difficulty = observation.get('difficulty', 'medium')
        focus_area = observation.get('focus_area')
        self.prompt = self.generate_question(difficulty, focus_area)
    
    def update_from_model_generation(self, model_output):
        """Extract generated question"""
        return model_output.strip()
    
    # ============ Role 2: Answer Synthesizer ============
    
    def synthesize_answer(self, question, retrieved_data):
        """
        Convert structured KG data into natural language answer
        Includes both formatting and biological interpretation
        """
        prompt = f"""You are a biomedical expert. Synthesize a comprehensive answer from KG data.

Original question: {question}

Retrieved data from knowledge graph:
{self._format_retrieved_data(retrieved_data)}

Task:
1. Format the data into a clear, natural language answer
2. Add biological interpretation and context where appropriate
3. If data is incomplete, acknowledge limitations
4. Cite specific numbers/entities from the data

Generate answer:"""
        
        return prompt
    
    def update_from_env_synthesis(self, observation):
        """Format observation for answer synthesis"""
        question = observation['question']
        retrieved_data = observation['retrieved_data']
        self.prompt = self.synthesize_answer(question, retrieved_data)
    
    def update_from_model_synthesis(self, model_output):
        """Extract synthesized answer"""
        return model_output.strip()
    
    # ============ Role 3: Answer Evaluator (Self-Critique) ============
    
    def evaluate_answer(self, question, answer):
        """
        Self-evaluate answer quality
        Returns score 0-1 and reasoning
        """
        prompt = f"""You are an answer quality evaluator. Rate this answer objectively.

Question: {question}
Answer: {answer}

Evaluate on:
1. Correctness: Does it answer the question?
2. Completeness: Is important information included?
3. Clarity: Is it well-formatted and understandable?
4. Accuracy: Are the facts/numbers correct?

Output JSON:
{{
    "score": <float 0-1>,
    "reasoning": "<brief explanation>",
    "strengths": "<what's good>",
    "weaknesses": "<what could improve>"
}}"""
        
        return prompt
    
    def update_from_env_evaluation(self, observation):
        """Format observation for answer evaluation"""
        question = observation['question']
        answer = observation['answer']
        self.prompt = self.evaluate_answer(question, answer)
    
    def update_from_model_evaluation(self, model_output):
        """Extract evaluation score and feedback"""
        import json
        try:
            eval_result = json.loads(model_output)
            return eval_result
        except:
            # Fallback parsing
            return {'score': 0.5, 'reasoning': 'Parse error'}
    
    # ============ Unified Interface ============
    
    def update_from_env(self, observation):
        """Route to appropriate role based on mode"""
        if self.mode == 'generation':
            self.update_from_env_generation(observation)
        elif self.mode == 'synthesis':
            self.update_from_env_synthesis(observation)
        elif self.mode == 'evaluation':
            self.update_from_env_evaluation(observation)
    
    def update_from_model(self, model_output):
        """Route to appropriate role based on mode"""
        if self.mode == 'generation':
            return self.update_from_model_generation(model_output)
        elif self.mode == 'synthesis':
            return self.update_from_model_synthesis(model_output)
        elif self.mode == 'evaluation':
            return self.update_from_model_evaluation(model_output)
    
    def _format_retrieved_data(self, retrieved_data):
        """Helper to format KG data for synthesis"""
        # Format nodes and edges into readable text
        formatted = []
        for step_data in retrieved_data:
            formatted.append(f"Query: {step_data['query']}")
            formatted.append(f"Result: {step_data['result']}")
        return '\n'.join(formatted)
```

**Key Features**:
- Three distinct roles in one agent
- Mode switching for different tasks
- Question generation for curriculum learning
- Answer synthesis with biological interpretation
- Self-evaluation for training signal

### 2.3 Experience Buffer for Rule Learning

**Location**: `agents/experience_buffer.py`

Implement `ExperienceBuffer` for accumulating and retrieving learned patterns:

```python
class ExperienceBuffer:
    """
    Stores successful query patterns and learned rules
    Automatically extracts patterns from high-reward episodes
    """
    
    def __init__(self, max_size=100):
        self.max_size = max_size
        self.experiences = []  # List of (pattern, context, reward, frequency)
        self.pattern_index = {}  # Pattern -> index mapping
        
    def add_episode(self, episode_data):
        """
        Extract and store patterns from successful episodes
        
        Args:
            episode_data: {
                'question': str,
                'cypher_trajectory': list,
                'reward': float,
                'execution_times': list,
                'success': bool
            }
        """
        if episode_data['reward'] < 0.7:
            return  # Only learn from successful episodes
        
        # Extract patterns
        patterns = self._extract_patterns(episode_data)
        
        for pattern in patterns:
            self._add_or_update_pattern(pattern)
    
    def _extract_patterns(self, episode_data):
        """
        Extract reusable patterns from episode
        
        Patterns include:
        - Query structure templates
        - Performance insights (execution time)
        - Common pitfalls avoided
        """
        patterns = []
        
        for step in episode_data['cypher_trajectory']:
            # Pattern 1: Fast query structures
            if step['execution_time_ms'] < 200:
                pattern = {
                    'type': 'fast_query',
                    'pattern': self._generalize_query(step['query']),
                    'context': self._extract_context(episode_data['question']),
                    'execution_time': step['execution_time_ms'],
                    'description': f"Fast query pattern (< 200ms)"
                }
                patterns.append(pattern)
            
            # Pattern 2: High-yield queries (lots of data)
            if step['num_results'] > 20:
                pattern = {
                    'type': 'high_yield',
                    'pattern': self._generalize_query(step['query']),
                    'context': self._extract_context(episode_data['question']),
                    'num_results': step['num_results'],
                    'description': f"High-yield query (returned {step['num_results']} results)"
                }
                patterns.append(pattern)
            
            # Pattern 3: Efficient stopping points
            if step == episode_data['cypher_trajectory'][-1] and episode_data['reward'] > 0.8:
                pattern = {
                    'type': 'stopping_point',
                    'pattern': f"Stop after {len(episode_data['cypher_trajectory'])} steps when data sufficient",
                    'context': self._extract_context(episode_data['question']),
                    'description': "Good stopping decision"
                }
                patterns.append(pattern)
        
        return patterns
    
    def _generalize_query(self, cypher_query):
        """
        Generalize Cypher query to a reusable pattern
        Replace specific values with placeholders
        """
        import re
        
        # Replace specific gene names with <GENE>
        generalized = re.sub(r"name = '[A-Z0-9]+'", "name = '<ENTITY>'", cypher_query)
        
        # Replace specific numbers with <NUM>
        generalized = re.sub(r"= \d+", "= <NUM>", generalized)
        
        # Extract structure
        if "MATCH" in generalized and "WHERE" in generalized:
            return "MATCH pattern + WHERE filter"
        elif "MATCH" in generalized:
            return "Simple MATCH pattern"
        
        return generalized
    
    def _extract_context(self, question):
        """Extract context keywords from question"""
        # Simple keyword extraction
        keywords = []
        if "gene" in question.lower():
            keywords.append("gene")
        if "snp" in question.lower():
            keywords.append("snp")
        if "interact" in question.lower():
            keywords.append("interaction")
        if "express" in question.lower():
            keywords.append("expression")
        
        return keywords
    
    def _add_or_update_pattern(self, pattern):
        """Add new pattern or update frequency of existing pattern"""
        pattern_key = f"{pattern['type']}:{pattern['pattern']}"
        
        if pattern_key in self.pattern_index:
            # Update existing pattern
            idx = self.pattern_index[pattern_key]
            self.experiences[idx]['frequency'] += 1
            self.experiences[idx]['avg_reward'] = (
                self.experiences[idx]['avg_reward'] * 0.9 + 
                pattern.get('reward', 0.8) * 0.1
            )
        else:
            # Add new pattern
            pattern['frequency'] = 1
            pattern['avg_reward'] = pattern.get('reward', 0.8)
            
            if len(self.experiences) >= self.max_size:
                # Remove least frequent pattern
                self._remove_least_frequent()
            
            self.experiences.append(pattern)
            self.pattern_index[pattern_key] = len(self.experiences) - 1
    
    def _remove_least_frequent(self):
        """Remove the least frequently used pattern"""
        if not self.experiences:
            return
        
        # Find pattern with lowest frequency * avg_reward
        min_score = float('inf')
        min_idx = 0
        
        for i, exp in enumerate(self.experiences):
            score = exp['frequency'] * exp['avg_reward']
            if score < min_score:
                min_score = score
                min_idx = i
        
        # Remove pattern
        removed_pattern = self.experiences.pop(min_idx)
        pattern_key = f"{removed_pattern['type']}:{removed_pattern['pattern']}"
        del self.pattern_index[pattern_key]
        
        # Rebuild index
        self.pattern_index = {
            f"{exp['type']}:{exp['pattern']}": i 
            for i, exp in enumerate(self.experiences)
        }
    
    def get_relevant_rules(self, question, top_k=5):
        """
        Retrieve most relevant learned rules for a question
        
        Returns:
            List of rule strings formatted for prompt
        """
        if not self.experiences:
            return []
        
        # Score patterns by relevance
        scored_patterns = []
        question_context = self._extract_context(question)
        
        for exp in self.experiences:
            # Relevance score based on context overlap
            context_overlap = len(set(question_context) & set(exp['context']))
            relevance = context_overlap / max(len(question_context), 1)
            
            # Combine relevance with frequency and reward
            score = (
                0.4 * relevance + 
                0.3 * min(exp['frequency'] / 10, 1.0) +
                0.3 * exp['avg_reward']
            )
            
            scored_patterns.append((score, exp))
        
        # Sort by score and take top_k
        scored_patterns.sort(reverse=True, key=lambda x: x[0])
        top_patterns = scored_patterns[:top_k]
        
        # Format for prompt
        rules = []
        for score, pattern in top_patterns:
            if pattern['type'] == 'fast_query':
                rule_text = f"For {pattern['context']}: Use pattern '{pattern['pattern']}' (fast: {pattern['execution_time']:.0f}ms)"
            elif pattern['type'] == 'high_yield':
                rule_text = f"For {pattern['context']}: Pattern '{pattern['pattern']}' returns many results"
            elif pattern['type'] == 'stopping_point':
                rule_text = f"For {pattern['context']}: {pattern['pattern']}"
            else:
                rule_text = pattern['description']
            
            rules.append({'pattern': rule_text, 'score': score})
        
        return rules
    
    def save(self, filepath):
        """Save experience buffer to disk"""
        import json
        with open(filepath, 'w') as f:
            json.dump({
                'experiences': self.experiences,
                'pattern_index': self.pattern_index
            }, f, indent=2)
    
    def load(self, filepath):
        """Load experience buffer from disk"""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.experiences = data['experiences']
            self.pattern_index = data['pattern_index']
```

**Key Features**:
- Automatically extracts patterns from high-reward episodes
- Tracks execution time patterns (fast vs slow queries)
- Maintains frequency and reward statistics
- Provides context-aware rule retrieval
- Persistent storage for cross-session learning

**Usage in Training Loop**:
```python
# After each epoch, update experience buffer
for episode in high_reward_episodes:  # reward > 0.7
    cypher_agent.experience_buffer.add_episode(episode)

# Save buffer periodically
cypher_agent.experience_buffer.save(f"experience_buffer_epoch_{epoch}.json")
```

### 2.4 Multi-Turn Graph Reasoning Environment

**Location**: `environments/graph_reasoning_env.py`

**Inherits from**: `rllm.environments.base.multi_turn_env.MultiTurnEnvironment`

Implement `GraphReasoningEnvironment(MultiTurnEnvironment)` following rllm framework:

```python
from rllm.environments.base.multi_turn_env import MultiTurnEnvironment
from typing import Any

class GraphReasoningEnvironment(MultiTurnEnvironment):
    """
    Environment for multi-step KG exploration
    Executes Cypher queries and returns results as observations
    
    Follows rllm.environments.base.multi_turn_env.MultiTurnEnvironment interface
    """
    
    def __init__(self, task: dict | None = None, max_turns: int = 5, api_url: str = None, **kwargs):
        super().__init__(task=task, max_turns=max_turns, **kwargs)
        self.api_url = api_url or "https://nzi5e9mb0f.execute-api.us-east-1.amazonaws.com/development/pank2-neo4j-api-development"
        self.query_history = []
        self.result_history = []
        
    def reset(self):
        """Reset environment for new episode (rllm interface)"""
        super().reset()  # Resets done, current_turn, history
        self.query_history = []
        self.result_history = []
        
        # Return initial observation and info
        initial_obs = {
            'question': self.task.get('question', '') if self.task else '',
            'turn': 0
        }
        return initial_obs, {}
    
    def step(self, action):
        """
        Execute Cypher query and return results (rllm interface)
        
        Args:
            action: Cypher query string or "DONE"
            
        Returns:
            observation: Next observation for agent
            reward: Step-level reward (optional, can be 0)
            done: Whether episode is complete
            info: Task dict with metadata
        """
        # Handle DONE signal
        if isinstance(action, str) and action.upper() == "DONE":
            self.done = True
            return {}, 0.0, True, self.task
        
        # Execute Cypher against Pankbase API
        cypher_query = action
        result = self._execute_cypher(cypher_query)
        
        self.query_history.append(cypher_query)
        self.result_history.append(result)
        self.current_turn += 1
        
        # Check if done
        if self.current_turn >= self.max_turns:
            self.done = True
        
        # Next observation
        observation = {
            'question': self.task.get('question', '') if self.task else '',
            'previous_query': cypher_query,
            'previous_result': result,
            'turn': self.current_turn,
            'history': {
                'queries': self.query_history,
                'results': self.result_history
            }
        }
        
        # Step-level reward (typically 0, final reward computed by reward function)
        step_reward = 0.0
        
        # Store metadata in task dict for reward function
        if self.task is None:
            self.task = {}
        self.task['cypher_trajectory'] = [
            {
                'query': q,
                'result': r,
                'success': r.get('success', False),
                'has_data': r.get('has_data', False),
                'num_results': r.get('num_results', 0),
                'execution_time_ms': r.get('execution_time_ms', 0)
            }
            for q, r in zip(self.query_history, self.result_history)
        ]
        
        return observation, step_reward, self.done, self.task
    
    def _execute_cypher(self, cypher):
        """Execute Cypher against Pankbase API and track execution time"""
        import requests
        import time
        
        start_time = time.time()
        
        try:
            response = requests.post(
                self.api_url,
                json={'query': cypher},
                timeout=60
            )
            
            execution_time_ms = (time.time() - start_time) * 1000
            
            if response.status_code == 200:
                return {
                    'success': True,
                    'has_data': self._check_has_data(response.json()),
                    'result': response.json(),
                    'num_results': self._count_results(response.json()),
                    'execution_time_ms': execution_time_ms
                }
            else:
                return {
                    'success': False,
                    'error': f"HTTP {response.status_code}",
                    'has_data': False,
                    'execution_time_ms': execution_time_ms
                }
        except Exception as e:
            execution_time_ms = (time.time() - start_time) * 1000
            return {
                'success': False,
                'error': str(e),
                'has_data': False,
                'execution_time_ms': execution_time_ms
            }
    
    def get_reward_and_next_obs(self, task: dict, action: Any) -> tuple[float, dict]:
        """
        Compute reward and next observation (rllm interface)
        
        This is called by MultiTurnEnvironment.step() internally.
        For Cypher generation, we return 0 reward at each step and compute
        final reward using the reward function after episode completes.
        
        Args:
            task: Task dictionary
            action: Cypher query string
            
        Returns:
            (reward, next_obs): Tuple of reward and next observation
        """
        # Execute and get next observation
        result = self._execute_cypher(action)
        
        next_obs = {
            'question': task.get('question', ''),
            'previous_result': result,
            'turn': self.current_turn + 1
        }
        
        # Return 0 reward (final reward computed by reward function)
        return 0.0, next_obs
    
    @staticmethod
    def from_dict(env_args: dict) -> "GraphReasoningEnvironment":
        """
        Create environment from dictionary (rllm interface)
        
        Args:
            env_args: Dictionary with environment configuration
            
        Returns:
            GraphReasoningEnvironment instance
        """
        return GraphReasoningEnvironment(**env_args)
    
    def _check_has_data(self, result):
        """Check if query returned actual data"""
        # Implementation depends on API response format
        if isinstance(result, dict):
            results_value = result.get('results', '')
            if isinstance(results_value, str):
                if 'no results' in results_value.lower():
                    return False
                if not results_value.strip():
                    return False
        return True
    
    def _count_results(self, result):
        """Count number of results returned"""
        # Implementation depends on API response format
        return len(result.get('nodes', []))
```

---

## Phase 2.5: Detailed Prompt Design (Critical)

### Prompt Architecture for Cypher Generator

**Challenge**: 14B model with 3072 token context limit, must include schema + history + learned rules

**Solution**: Dynamic prompt construction with priority-based compression

```python
class PromptBuilder:
    """
    Builds optimized prompts for Cypher Generator
    Manages token budget and prioritizes information
    """
    
    TOKEN_BUDGET = {
        'system_rules': 200,      # Fixed: Syntax rules, output format
        'learned_rules': 150,     # Dynamic: Top 5 relevant patterns
        'schema': 800,            # Dynamic: Filtered by question relevance
        'question': 100,          # Fixed: User question
        'history': 1400,          # Dynamic: Compressed previous steps
        'instruction': 100,       # Fixed: Current step instruction
        'buffer': 322             # Safety buffer
    }
    
    def build_prompt(self, question, schema, history, learned_rules, current_step):
        """Build prompt within token budget"""
        
        # 1. System rules (always included, 200 tokens)
        system_rules = self._get_system_rules()
        
        # 2. Learned rules (top 5 relevant, ~150 tokens)
        formatted_rules = self._format_learned_rules(learned_rules[:5])
        
        # 3. Schema (filtered by question, ~800 tokens)
        relevant_schema = self._filter_schema(schema, question, history)
        
        # 4. History (compressed, ~1400 tokens)
        compressed_history = self._compress_history(history, max_tokens=1400)
        
        # 5. Assemble prompt
        prompt = f"""{system_rules}

{formatted_rules}

Schema (relevant parts):
{relevant_schema}

Question: {question}

{compressed_history}

Step {current_step + 1}: Generate next Cypher query or output DONE:"""
        
        return prompt
    
    def _get_system_rules(self):
        """Core syntax and formatting rules (explicit, always included)"""
        return """You are a Cypher query generator for a biomedical knowledge graph.

CRITICAL RULES:
1. Every relationship MUST have a variable: [r:type] not [:type]
2. Always use WHERE clause to filter (never return ALL nodes)
3. Return format: WITH collect(DISTINCT ...) AS nodes, collect(DISTINCT ...) AS edges RETURN nodes, edges;
4. Output DONE when you have sufficient data to answer the question
5. Check previous results before generating next query

PERFORMANCE RULES:
- Prefer specific filters over broad queries (faster execution)
- Limit results when possible (LIMIT clause)
- Avoid cartesian products (always specify relationship direction)"""
    
    def _format_learned_rules(self, rules):
        """Format learned patterns from experience buffer"""
        if not rules:
            return ""
        
        formatted = "LEARNED PATTERNS (from experience):\n"
        for i, rule in enumerate(rules, 1):
            formatted += f"  {i}. {rule['pattern']}\n"
        
        return formatted
    
    def _filter_schema(self, full_schema, question, history):
        """
        Extract only relevant schema parts based on question and history
        Reduces schema from ~5000 tokens to ~800 tokens
        """
        # Extract entities mentioned in question
        mentioned_entities = self._extract_entities(question)
        
        # Extract entities used in previous queries
        if history:
            for step in history:
                mentioned_entities.update(self._extract_entities(step['query']))
        
        # Build minimal schema with only relevant node/edge types
        relevant_schema = {
            'nodes': {},
            'edges': {}
        }
        
        # Add mentioned node types and their neighbors
        for node_type in full_schema['nodes']:
            if any(entity in node_type.lower() for entity in mentioned_entities):
                relevant_schema['nodes'][node_type] = full_schema['nodes'][node_type]
        
        # Add edges connecting relevant nodes
        for edge_type in full_schema['edges']:
            edge_info = full_schema['edges'][edge_type]
            if (edge_info['source'] in relevant_schema['nodes'] or 
                edge_info['target'] in relevant_schema['nodes']):
                relevant_schema['edges'][edge_type] = edge_info
        
        # Format compactly
        return self._format_compact_schema(relevant_schema)
    
    def _compress_history(self, history, max_tokens):
        """
        Compress query history to fit token budget
        Prioritize recent steps and important results
        """
        if not history:
            return ""
        
        compressed = "Previous exploration:\n"
        
        # Always include last 2 steps in full detail
        recent_steps = history[-2:]
        
        # Summarize older steps
        older_steps = history[:-2]
        
        if older_steps:
            total_results = sum(step['num_results'] for step in older_steps)
            compressed += f"Steps 1-{len(older_steps)}: Retrieved {total_results} total entities\n\n"
        
        # Recent steps with detail
        for i, step in enumerate(recent_steps, start=len(older_steps) + 1):
            exec_time = step.get('execution_time_ms', 0)
            time_indicator = "⚡" if exec_time < 200 else "⏱️" if exec_time < 500 else "🐌"
            
            compressed += f"Step {i}:\n"
            compressed += f"  Query: {step['query']}\n"
            compressed += f"  Results: {step['num_results']} entities {time_indicator} ({exec_time:.0f}ms)\n"
            
            # Include summary of results (not full data)
            if step['num_results'] > 0:
                compressed += f"  Summary: {step['result_summary']}\n"
            else:
                compressed += f"  Summary: No results found\n"
            
            compressed += "\n"
        
        return compressed
    
    def _extract_entities(self, text):
        """Extract entity types mentioned in text"""
        entities = set()
        
        # Common entity keywords
        entity_keywords = {
            'gene', 'genes', 'snp', 'snps', 'disease', 'diseases',
            'cell', 'cells', 'protein', 'proteins', 'interaction',
            'expression', 'variant', 'variants'
        }
        
        text_lower = text.lower()
        for keyword in entity_keywords:
            if keyword in text_lower:
                entities.add(keyword.rstrip('s'))  # Normalize to singular
        
        return entities
    
    def _format_compact_schema(self, schema):
        """Format schema in compact form"""
        formatted = ""
        
        # Node types
        formatted += "Node types:\n"
        for node_type, props in schema['nodes'].items():
            key_props = props.get('key_properties', ['id', 'name'])
            formatted += f"  - {node_type}: {', '.join(key_props)}\n"
        
        # Edge types
        formatted += "\nRelationship types:\n"
        for edge_type, info in schema['edges'].items():
            formatted += f"  - {edge_type}: {info['source']} -> {info['target']}\n"
        
        return formatted
```

**Key Design Decisions**:

1. **Fixed vs Dynamic Sections**:
   - Fixed: System rules, question, instruction (400 tokens)
   - Dynamic: Schema, history, learned rules (2350 tokens)

2. **Schema Filtering**:
   - Start with entities in question
   - Add entities from previous queries
   - Include connected node/edge types
   - Result: ~800 tokens vs ~5000 tokens full schema

3. **History Compression**:
   - Full detail for last 2 steps
   - Summary for older steps
   - Include execution time indicators
   - Result: ~1400 tokens for 5-step trajectory

4. **Learned Rules Integration**:
   - Top 5 most relevant patterns
   - Context-aware retrieval
   - Formatted as bullet points
   - Result: ~150 tokens

5. **Execution Time Feedback**:
   - Visual indicators (⚡ fast, ⏱️ ok, 🐌 slow)
   - Explicit millisecond values
   - Implicit learning through reward
   - Explicit guidance through prompt

**Example Prompt Output** (Step 2 of 5):

```
You are a Cypher query generator for a biomedical knowledge graph.

CRITICAL RULES:
1. Every relationship MUST have a variable: [r:type] not [:type]
2. Always use WHERE clause to filter (never return ALL nodes)
...

LEARNED PATTERNS (from experience):
  1. For gene queries: Use pattern 'MATCH + WHERE filter' (fast: 150ms)
  2. For interaction queries: Pattern returns many results efficiently
  3. Stop after 2-3 steps when data sufficient for simple questions

Schema (relevant parts):
Node types:
  - gene: id, name, chr, start_loc, end_loc
  - snp: id, chr, start_loc, ref, alt
Relationship types:
  - physical_interaction: gene -> gene
  - part_of_QTL_signal: snp -> gene

Question: What genes interact with INS?

Previous exploration:
Step 1:
  Query: MATCH (g1:gene)-[r:physical_interaction]->(g2:gene) WHERE g1.name = 'INS' ...
  Results: 23 entities ⚡ (145ms)
  Summary: Found 23 genes with physical interactions to INS

Step 2: Generate next Cypher query or output DONE:
```

**Token Count**: ~2,100 tokens (within 3,072 limit with buffer)

---

## Phase 3: Reward Functions (Days 8-10)

### 3.1 LLM Judge Client

**Location**: `rewards/llm_judge.py`

Implement `LLMJudge`:

```python
class LLMJudge:
    """
    External LLM judge for answer quality evaluation
    Uses vLLM server for fast batch inference
    """
    
    def __init__(self, vllm_url="http://localhost:8001/v1", model_name="qwen-judge"):
        self.vllm_url = vllm_url
        self.model_name = model_name
    
    def evaluate_answer(self, question, answer, ground_truth=None):
        """
        Evaluate answer quality
        
        Returns:
            {
                'score': float 0-1,
                'correctness': float 0-1,
                'completeness': float 0-1,
                'clarity': float 0-1,
                'reasoning': str
            }
        """
        prompt = f"""Evaluate this answer to a biomedical question.

Question: {question}
Answer: {answer}
{f'Ground truth: {ground_truth}' if ground_truth else ''}

Rate on scale 0-1:
1. Correctness: Does it answer the question accurately?
2. Completeness: Is important information included?
3. Clarity: Is it well-formatted and understandable?

Output JSON:
{{
    "correctness": <float 0-1>,
    "completeness": <float 0-1>,
    "clarity": <float 0-1>,
    "overall_score": <float 0-1>,
    "reasoning": "<brief explanation>"
}}"""
        
        response = requests.post(
            f"{self.vllm_url}/chat/completions",
            json={
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 500,
                "temperature": 0.3
            }
        )
        
        result = response.json()
        content = result['choices'][0]['message']['content']
        
        try:
            eval_result = json.loads(content)
            return eval_result
        except:
            return {
                'score': 0.5,
                'correctness': 0.5,
                'completeness': 0.5,
                'clarity': 0.5,
                'reasoning': 'Parse error'
            }
    
    def evaluate_cypher(self, question, cypher, execution_result):
        """
        Evaluate Cypher query quality
        
        Returns:
            {
                'score': float 0-1,
                'syntax_correct': bool,
                'semantically_correct': bool,
                'reasoning': str
            }
        """
        prompt = f"""Evaluate this Cypher query for a biomedical KG question.

Question: {question}
Cypher: {cypher}
Execution result: {execution_result.get('success', False)}

Evaluate:
1. Syntax: Is the Cypher syntactically correct?
2. Semantics: Does it correctly translate the question?
3. Efficiency: Is it reasonably efficient?

Output JSON:
{{
    "syntax_correct": <bool>,
    "semantically_correct": <bool>,
    "efficiency_score": <float 0-1>,
    "overall_score": <float 0-1>,
    "reasoning": "<brief explanation>"
}}"""
        
        response = requests.post(
            f"{self.vllm_url}/chat/completions",
            json={
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 300,
                "temperature": 0.3
            }
        )
        
        result = response.json()
        content = result['choices'][0]['message']['content']
        
        try:
            eval_result = json.loads(content)
            return eval_result
        except:
            return {
                'score': 0.5,
                'syntax_correct': False,
                'semantically_correct': False,
                'reasoning': 'Parse error'
            }
```

### 3.2 Orchestrator Reward Function

**Location**: `rewards/orchestrator_reward.py`

**Uses**: `rllm.rewards.reward_types.RewardOutput`

```python
from rllm.rewards.reward_types import RewardOutput

def orchestrator_reward_fn(task_info: dict, action: str) -> RewardOutput:
    """
    Reward function for Orchestrator Agent (rllm interface)
    
    Emphasizes:
    - Answer quality (primary)
    - Self-evaluation accuracy (secondary)
    - Question quality during generation (training time)
    
    Args:
        task_info: Task dictionary with:
            - mode: 'generation' | 'synthesis'
            - question: str
            - cypher_trajectory: list (if synthesis mode)
            - external_judge_score: float
            - self_eval_score: float (if synthesis mode)
        action: Agent's response (generated question or synthesized answer)
    
    Returns:
        RewardOutput with reward value and metadata
    """
    mode = task_info.get('mode', 'synthesis')
    
    if mode == 'generation':
        # Reward for question generation (tour guide role)
        return _compute_question_generation_reward(task_info, action)
    
    elif mode == 'synthesis':
        # Reward for answer synthesis + evaluation
        return _compute_answer_synthesis_reward(task_info, action)


def _compute_question_generation_reward(task_info: dict, action: str):
    """
    Reward for generating good training questions
    
    Good questions:
    - Are answerable by the database
    - Lead to successful Cypher generation
    - Have appropriate difficulty
    - Are diverse from recent questions
    
    Args:
        task_info: Task dictionary with metadata
        action: Generated question string
    """
    question = action
    cypher_success_rate = task_info.get('cypher_success_rate', 0.0)
    external_judge = task_info.get('external_judge_score', 0.5)
    diversity_score = task_info.get('diversity_score', 0.5)
    
    # Question is good if:
    # 1. Cypher Generator can answer it (not too hard, not too easy)
    # 2. External judge thinks it's valid
    # 3. It's diverse from recent questions
    
    # Optimal success rate is around 0.5-0.7 (challenging but achievable)
    difficulty_score = 1.0 - abs(cypher_success_rate - 0.6) * 2
    difficulty_score = max(0.0, min(1.0, difficulty_score))
    
    reward = (
        0.4 * external_judge +      # Question validity
        0.3 * difficulty_score +    # Appropriate difficulty
        0.3 * diversity_score       # Diversity
    )
    
    return RewardOutput(
        reward=reward,
        metadata={
            'external_judge': external_judge,
            'difficulty_score': difficulty_score,
            'diversity_score': diversity_score,
            'cypher_success_rate': cypher_success_rate
        },
        is_correct=(reward > 0.7)
    )


def _compute_answer_synthesis_reward(task_info: dict, action: str):
    """
    Reward for synthesizing good answers
    
    Good answers:
    - High quality according to external judge (primary)
    - Self-evaluation is accurate (calibration)
    - Efficiently uses retrieved data
    
    Args:
        task_info: Task dictionary with metadata
        action: Synthesized answer string
    """
    external_judge = task_info.get('external_judge_score', 0.5)
    self_eval = task_info.get('self_eval_score', 0.5)
    cypher_quality = task_info.get('cypher_quality_score', 0.5)
    
    # Calibration: How well does self-eval match external judge?
    calibration_score = 1.0 - abs(external_judge - self_eval)
    
    reward = (
        0.6 * external_judge +      # Answer quality (primary)
        0.2 * calibration_score +   # Self-awareness
        0.2 * cypher_quality        # Retrieval quality (shared with Cypher Agent)
    )
    
    return RewardOutput(
        reward=reward,
        metadata={
            'external_judge': external_judge,
            'self_eval': self_eval,
            'calibration': calibration_score,
            'cypher_quality': cypher_quality
        },
        is_correct=(external_judge > 0.7)
    )
```

### 3.3 Cypher Generator Reward Function

**Location**: `rewards/cypher_reward.py`

**Uses**: `rllm.rewards.reward_types.RewardOutput`

```python
from rllm.rewards.reward_types import RewardOutput
import numpy as np

def cypher_generator_reward_fn(task_info: dict, action: str) -> RewardOutput:
    """
    Reward function for Cypher Generator Agent (rllm interface)
    
    Emphasizes:
    - Final answer quality (shared with Orchestrator)
    - Cypher correctness (syntax, execution)
    - Retrieval efficiency (fewer steps, more data)
    - Execution time (faster queries preferred)
    - Stopping decision (learns when to say DONE)
    
    Args:
        task_info: Task dictionary with:
            - question: str
            - cypher_trajectory: list of dicts with query, result, success, execution_time_ms, num_results
            - external_judge_score: float
            - final_answer: str (optional)
        action: Final Cypher query or full trajectory (not used, info in task_info)
    
    Returns:
        RewardOutput with reward value and metadata
    """
    external_judge = task_info.get('external_judge_score', 0.5)
    cypher_trajectory = task_info.get('cypher_trajectory', [])
    num_steps = len(cypher_trajectory)
    
    # Component 1: Cypher correctness (30%)
    cypher_scores = []
    for step in cypher_trajectory:
        step_score = _evaluate_cypher_step(step)
        cypher_scores.append(step_score)
    
    avg_cypher_score = np.mean(cypher_scores) if cypher_scores else 0.0
    
    # Component 2: Retrieval efficiency (15%)
    total_data_retrieved = sum(
        step['result'].get('num_results', 0) 
        for step in cypher_trajectory
    )
    
    # Efficiency: More data with fewer steps is better
    efficiency_score = min(1.0, total_data_retrieved / (num_steps * 10))
    
    # Component 3: Execution time (15%)
    # Reward faster queries, penalize slow ones
    total_execution_time = sum(
        step.get('execution_time_ms', 0) 
        for step in cypher_trajectory
    )
    avg_execution_time = total_execution_time / max(num_steps, 1)
    
    # Time score: exponential decay
    # < 100ms: 1.0, 500ms: 0.6, 1000ms: 0.4, > 2000ms: 0.2
    time_score = np.exp(-avg_execution_time / 1000.0)
    time_score = max(0.2, min(1.0, time_score))
    
    # Penalty for too many steps
    step_penalty = max(0.0, (num_steps - 3) * 0.05)  # Penalty after 3 steps
    
    # Component 4: Stopping decision (10%)
    # Did agent stop at appropriate time?
    if num_steps < 2 and total_data_retrieved < 5:
        stopping_penalty = 0.2  # Stopped too early
    elif num_steps >= 5 and cypher_scores[-1] < 0.3:
        stopping_penalty = 0.1  # Should have stopped earlier
  else:
        stopping_penalty = 0.0
    
    # Final reward
    reward = (
        0.4 * external_judge +          # Answer quality (shared) - 40%
        0.3 * avg_cypher_score +        # Cypher correctness - 30%
        0.15 * efficiency_score +       # Retrieval efficiency - 15%
        0.15 * time_score -             # Execution time - 15%
        step_penalty -                  # Step penalty
        stopping_penalty                # Stopping decision
    )
    
    reward = max(0.0, min(1.0, reward))  # Clip to [0, 1]
    
    return RewardOutput(
        reward=reward,
        metadata={
            'external_judge': external_judge,
            'avg_cypher_score': avg_cypher_score,
            'efficiency_score': efficiency_score,
            'time_score': time_score,
            'avg_execution_time_ms': avg_execution_time,
            'total_execution_time_ms': total_execution_time,
            'num_steps': num_steps,
            'step_penalty': step_penalty,
            'stopping_penalty': stopping_penalty,
            'total_data_retrieved': total_data_retrieved
        },
        is_correct=(external_judge > 0.7)
    )


def _evaluate_cypher_step(step):
    """
    Evaluate a single Cypher query step
    
    Returns score 0-1 based on:
    - Syntax correctness
    - Execution success
    - Data retrieval
    """
    if not step.get('success', False):
        return 0.0  # Failed execution
    
    if not step['result'].get('has_data', False):
        return 0.3  # Executed but no data
    
    # Syntax validation (using existing validator)
    from PankBaseAgent.text_to_cypher.src.cypher_validator import validate_cypher
    validation = validate_cypher(step['query'])
    syntax_score = validation['score'] / 100.0
    
    # Combined score
    return 0.6 * syntax_score + 0.4 * 1.0  # Syntax + execution success
```

### 3.4 Reward Design Discussion

**Key Principle**: Both agents get rewards based on **final answer quality**, but with different emphases:

| Component | Orchestrator Weight | Cypher Generator Weight |
|-----------|---------------------|-------------------------|
| Final answer quality (external judge) | 60% | 40% |
| Agent-specific skill | 20% (calibration) | 30% (Cypher correctness) |
| Efficiency | 20% (data utilization) | 15% (retrieval efficiency) |
| Execution time | N/A | 15% (query speed) |

**Cypher Generator Reward Breakdown**:
- **40%** Answer quality (shared) - Does retrieved data lead to good answer?
- **30%** Cypher correctness - Syntax, execution success, semantic correctness
- **15%** Retrieval efficiency - Data retrieved per step
- **15%** Execution time - Faster queries preferred (< 200ms ideal)

**Execution Time Scoring**:
```python
time_score = exp(-avg_execution_time_ms / 1000.0)
# < 100ms  → 1.0 (excellent)
# 200ms    → 0.82 (good)
# 500ms    → 0.61 (acceptable)
# 1000ms   → 0.37 (slow)
# 2000ms+  → 0.20 (very slow, floor)
```

**Why similar but different?**
- **Shared signal**: Both agents succeed/fail together (collaborative)
- **Different emphasis**: Each agent focuses on its core competency
- **Balanced incentives**: Prevents one agent from dominating
- **Execution time**: Only Cypher Generator cares about query speed

---

## Phase 4: Training Orchestration (Days 11-14)

### 4.1 Curriculum Manager

**Location**: `training/curriculum.py`

```python
class CurriculumManager:
    """
    Manages curriculum progression for collaborative training
    Difficulty increases as both agents improve together
    """
    
STAGES = {
        'easy': {
            'max_hops': 2,
            'max_turns': 3,
            'target_success': 0.7,
            'epochs': 10,
            'description': '1-2 hop queries, simple filters'
        },
        'medium': {
            'max_hops': 3,
            'max_turns': 4,
            'target_success': 0.5,
            'epochs': 15,
            'description': '2-3 hops, multiple filters, aggregation'
        },
        'hard': {
            'max_hops': 5,
            'max_turns': 5,
            'target_success': 0.4,
            'epochs': 20,
            'description': '3+ hops, complex reasoning, multiple entities'
        }
    }
    
    def __init__(self):
        self.current_stage = 'easy'
        self.stage_history = []
    
    def should_advance(self, recent_performance):
        """Check if should move to harder stage"""
        if len(recent_performance) < 50:
            return False
        
    avg_success = np.mean(recent_performance[-100:])
        target = self.STAGES[self.current_stage]['target_success']
        
        # Advance if consistently exceeding target by 10%
        return avg_success > target + 0.1
    
    def should_regress(self, recent_performance):
        """Check if should move to easier stage"""
        if len(recent_performance) < 50:
            return False
        
    avg_success = np.mean(recent_performance[-100:])
        target = self.STAGES[self.current_stage]['target_success']
        
        # Regress if consistently below target by 20%
        return avg_success < target - 0.2
    
    def update_stage(self, recent_performance):
        """Update curriculum stage based on performance"""
        if self.should_advance(recent_performance):
            if self.current_stage == 'easy':
                self.current_stage = 'medium'
                print("📈 Advancing to MEDIUM difficulty")
            elif self.current_stage == 'medium':
                self.current_stage = 'hard'
                print("📈 Advancing to HARD difficulty")
        
        elif self.should_regress(recent_performance):
            if self.current_stage == 'hard':
                self.current_stage = 'medium'
                print("📉 Regressing to MEDIUM difficulty")
            elif self.current_stage == 'medium':
                self.current_stage = 'easy'
                print("📉 Regressing to EASY difficulty")
        
        self.stage_history.append(self.current_stage)
        return self.current_stage
    
    def get_stage_config(self):
        """Get current stage configuration"""
        return self.STAGES[self.current_stage]
```

### 4.2 Main Training Orchestration Script

**Location**: `train_collaborative_system.py`

```python
#!/usr/bin/env python3
"""
Collaborative Multi-Agent Training
Trains Orchestrator + Cypher Generator together
"""

import numpy as np
from pathlib import Path
import subprocess
import json
from tqdm import tqdm

from agents.orchestrator_agent import OrchestratorAgent
from agents.cypher_generator_agent import MultiStepCypherAgent
from environments.graph_reasoning_env import GraphReasoningEnvironment
from rewards.llm_judge import LLMJudge
from rewards.orchestrator_reward import orchestrator_reward_fn
from rewards.cypher_reward import cypher_generator_reward_fn
from training.curriculum import CurriculumManager


def run_collaborative_episode(question, orchestrator, cypher_agent, env, max_turns=5):
    """
    Run one collaborative episode:
    1. Orchestrator receives question (or generates it)
    2. Cypher Generator explores KG (multi-step)
    3. Orchestrator synthesizes answer
    4. Orchestrator evaluates answer
    
    Returns:
        episode_data: Full trajectory with rewards
    """
    # Reset agents and environment
    cypher_agent.reset()
    observation = env.reset(question)
    
    # Multi-step KG exploration by Cypher Generator
    cypher_trajectory = []
    for step in range(max_turns):
        # Generate Cypher query
        cypher_agent.update_from_env(observation)
        cypher_query = cypher_agent.generate()  # Model inference
        
        if cypher_agent.should_stop():
            break
        
        # Execute in environment
        next_obs, step_reward, done, info = env.step(cypher_query)
        
        cypher_trajectory.append({
            'query': cypher_query,
            'result': next_obs['previous_result'],
            'success': info['execution_success'],
            'has_data': info['has_data']
        })
        
        observation = next_obs
        
        if done:
            break
    
    # Orchestrator synthesizes answer
    orchestrator.mode = 'synthesis'
    orchestrator.update_from_env({
        'question': question,
        'retrieved_data': cypher_trajectory
    })
    final_answer = orchestrator.generate()  # Model inference
    
    # Orchestrator self-evaluates
    orchestrator.mode = 'evaluation'
    orchestrator.update_from_env({
        'question': question,
        'answer': final_answer
    })
    self_eval = orchestrator.generate()  # Model inference
    
    return {
        'question': question,
        'cypher_trajectory': cypher_trajectory,
        'final_answer': final_answer,
        'self_eval': self_eval,
        'num_steps': len(cypher_trajectory)
    }


def train_one_epoch(epoch, stage_config, orchestrator_ckpt, cypher_ckpt):
    """
    Train one epoch of collaborative system
    
    Steps:
    1. Orchestrator generates training questions (tour guide)
    2. Run collaborative episodes (Cypher explores, Orchestrator synthesizes)
    3. External LLM judge evaluates all answers
    4. Compute rewards for both agents
    5. Train both agents with PPO/GRPO
    """
    
    print(f"\n{'='*80}")
    print(f"Epoch {epoch} - Stage: {stage_config['description']}")
    print(f"{'='*80}\n")
    
    # Initialize components
    judge = LLMJudge()
    env = GraphReasoningEnvironment(
        api_url="https://nzi5e9mb0f.execute-api.us-east-1.amazonaws.com/development/pank2-neo4j-api-development",
        max_turns=stage_config['max_turns']
    )
    
    # Step 1: Generate training questions (Orchestrator as tour guide)
    print("📝 Generating training questions...")
    orchestrator_gen = load_orchestrator_for_inference(orchestrator_ckpt, mode='generation')
    
    questions = []
    for i in tqdm(range(512), desc="Question generation"):
        observation = {
            'difficulty': stage_config.get('difficulty', 'medium'),
            'focus_area': None,  # Can add curriculum focus
            'max_hops': stage_config['max_hops']
        }
        orchestrator_gen.update_from_env(observation)
        question = orchestrator_gen.generate()
        questions.append(question)
    
    # Step 2: Run collaborative episodes
    print("\n🔄 Running collaborative episodes...")
    episodes = []
    
    orchestrator_synth = load_orchestrator_for_inference(orchestrator_ckpt, mode='synthesis')
    cypher_agent = load_cypher_agent_for_inference(cypher_ckpt)
    
    for question in tqdm(questions, desc="Episodes"):
        episode = run_collaborative_episode(
            question=question,
            orchestrator=orchestrator_synth,
            cypher_agent=cypher_agent,
            env=env,
            max_turns=stage_config['max_turns']
        )
        episodes.append(episode)
    
    # Step 3: External LLM judge evaluation
    print("\n⚖️  Evaluating with LLM judge...")
    for episode in tqdm(episodes, desc="Judging"):
        judge_result = judge.evaluate_answer(
            question=episode['question'],
            answer=episode['final_answer']
        )
        episode['external_judge_score'] = judge_result['overall_score']
        episode['judge_feedback'] = judge_result
        
        # Also evaluate Cypher quality
        cypher_quality_scores = []
        for step in episode['cypher_trajectory']:
            cypher_eval = judge.evaluate_cypher(
                question=episode['question'],
                cypher=step['query'],
                execution_result=step
            )
            cypher_quality_scores.append(cypher_eval['overall_score'])
        
        episode['cypher_quality_score'] = np.mean(cypher_quality_scores) if cypher_quality_scores else 0.0
    
    # Step 4: Compute rewards
    print("\n💰 Computing rewards...")
    
    # Orchestrator rewards (for question generation)
    orchestrator_gen_episodes = []
    for i, question in enumerate(questions):
        # Compute how well Cypher Generator did on this question
        cypher_success = 1.0 if episodes[i]['external_judge_score'] > 0.6 else 0.0
        
        gen_episode = {
            'mode': 'generation',
            'question': question,
            'cypher_success_rate': cypher_success,
            'external_judge_score': episodes[i]['external_judge_score'],
            'diversity_score': compute_diversity_score(question, questions[:i])
        }
        
        reward = orchestrator_reward_fn(gen_episode)
        gen_episode['reward'] = reward.reward
        orchestrator_gen_episodes.append(gen_episode)
    
    # Orchestrator rewards (for answer synthesis)
    orchestrator_synth_episodes = []
    for episode in episodes:
        synth_episode = {
            'mode': 'synthesis',
            'question': episode['question'],
            'answer': episode['final_answer'],
            'self_eval_score': episode['self_eval'].get('score', 0.5),
            'external_judge_score': episode['external_judge_score'],
            'cypher_quality_score': episode['cypher_quality_score']
        }
        
        reward = orchestrator_reward_fn(synth_episode)
        synth_episode['reward'] = reward.reward
        orchestrator_synth_episodes.append(synth_episode)
    
    # Cypher Generator rewards
    cypher_episodes = []
    for episode in episodes:
        cypher_episode = {
            'question': episode['question'],
            'cypher_trajectory': episode['cypher_trajectory'],
            'final_answer': episode['final_answer'],
            'external_judge_score': episode['external_judge_score'],
            'num_steps': episode['num_steps']
        }
        
        reward = cypher_generator_reward_fn(cypher_episode)
        cypher_episode['reward'] = reward.reward
        cypher_episodes.append(cypher_episode)
    
    # Step 5: Create datasets for training
    print("\n📦 Creating training datasets...")
    
    # Combine question generation + answer synthesis for Orchestrator
    orchestrator_dataset = create_orchestrator_dataset(
        orchestrator_gen_episodes + orchestrator_synth_episodes
    )
    
    cypher_dataset = create_cypher_dataset(cypher_episodes)
    
    # Register datasets
    from rllm.data import DatasetRegistry
    DatasetRegistry.register_dataset(f"orchestrator_epoch_{epoch}", orchestrator_dataset)
    DatasetRegistry.register_dataset(f"cypher_epoch_{epoch}", cypher_dataset)
    
    # Step 6: Train both agents
    print("\n🎓 Training Orchestrator Agent...")
    subprocess.run([
        "python", "train_orchestrator_rl.py",
        f"data.train_files=orchestrator_epoch_{epoch}",
        f"actor_rollout_ref.model.path={orchestrator_ckpt}",
        "trainer.total_epochs=1",
        f"output_dir=checkpoints/orchestrator/epoch_{epoch}"
    ])
    
    print("\n🎓 Training Cypher Generator Agent...")
    subprocess.run([
        "python", "train_cypher_rl.py",
        f"data.train_files=cypher_epoch_{epoch}",
        f"actor_rollout_ref.model.path={cypher_ckpt}",
        "trainer.total_epochs=1",
        f"output_dir=checkpoints/cypher/epoch_{epoch}"
    ])
    
    # Step 7: Compute metrics
    metrics = {
        'avg_orchestrator_gen_reward': np.mean([e['reward'] for e in orchestrator_gen_episodes]),
        'avg_orchestrator_synth_reward': np.mean([e['reward'] for e in orchestrator_synth_episodes]),
        'avg_cypher_reward': np.mean([e['reward'] for e in cypher_episodes]),
        'avg_external_judge_score': np.mean([e['external_judge_score'] for e in episodes]),
        'success_rate': np.mean([e['external_judge_score'] > 0.7 for e in episodes]),
        'avg_num_steps': np.mean([e['num_steps'] for e in episodes])
    }
    
    print(f"\n📊 Epoch {epoch} Metrics:")
    print(f"  Orchestrator Gen Reward: {metrics['avg_orchestrator_gen_reward']:.3f}")
    print(f"  Orchestrator Synth Reward: {metrics['avg_orchestrator_synth_reward']:.3f}")
    print(f"  Cypher Reward: {metrics['avg_cypher_reward']:.3f}")
    print(f"  External Judge Score: {metrics['avg_external_judge_score']:.3f}")
    print(f"  Success Rate: {metrics['success_rate']:.1%}")
    print(f"  Avg Steps: {metrics['avg_num_steps']:.1f}")
    
    return metrics


def main():
    """Main training loop with curriculum"""
    
    # Initialize curriculum
    curriculum = CurriculumManager()
    
    # Starting checkpoints (from SFT)
    orchestrator_ckpt = "models/qwen2.5-14b"  # Base model or SFT checkpoint
    cypher_ckpt = "outputs/text2cypher_sft/checkpoint_epoch_3"  # SFT checkpoint
    
    performance_history = []
    
    for epoch in range(100):  # Max epochs
        stage_config = curriculum.get_stage_config()
        
        # Train one epoch
        metrics = train_one_epoch(
            epoch=epoch,
            stage_config=stage_config,
            orchestrator_ckpt=orchestrator_ckpt,
            cypher_ckpt=cypher_ckpt
        )
        
        performance_history.append(metrics['success_rate'])
        
        # Update checkpoints
        orchestrator_ckpt = f"checkpoints/orchestrator/epoch_{epoch}"
        cypher_ckpt = f"checkpoints/cypher/epoch_{epoch}"
        
        # Update curriculum
        curriculum.update_stage(performance_history)
        
        # Save metrics
        save_metrics(epoch, curriculum.current_stage, metrics)
        
        # Check completion
        if curriculum.current_stage == 'hard' and len(performance_history) > 20:
            recent_success = np.mean(performance_history[-20:])
            if recent_success > 0.75:
                print("\n🎉 Training complete! System has mastered hard questions.")
                break
    
    print("\n" + "="*80)
    print("Training finished!")
    print(f"Final stage: {curriculum.current_stage}")
    print(f"Final success rate: {performance_history[-1]:.1%}")
    print("="*80)


def compute_diversity_score(question, previous_questions):
    """Compute diversity score for a question"""
    if not previous_questions:
        return 1.0
    
    # Simple diversity: Check for repeated keywords
    question_words = set(question.lower().split())
    
    similarities = []
    for prev_q in previous_questions[-50:]:  # Check last 50
        prev_words = set(prev_q.lower().split())
        overlap = len(question_words & prev_words) / max(len(question_words), 1)
        similarities.append(overlap)
    
    avg_similarity = np.mean(similarities)
    diversity = 1.0 - avg_similarity
    
    return max(0.0, min(1.0, diversity))


def create_orchestrator_dataset(episodes):
    """Create dataset for Orchestrator training"""
    # Format episodes for rLLM training
    # Implementation depends on rLLM dataset format
    pass


def create_cypher_dataset(episodes):
    """Create dataset for Cypher Generator training"""
    # Format episodes for rLLM training
    # Implementation depends on rLLM dataset format
    pass


def save_metrics(epoch, stage, metrics):
    """Save training metrics"""
    metrics_file = Path("logs/training_metrics.jsonl")
    metrics_file.parent.mkdir(exist_ok=True)
    
    with open(metrics_file, 'a') as f:
        record = {
            'epoch': epoch,
            'stage': stage,
            **metrics
        }
        f.write(json.dumps(record) + '\n')


if __name__ == "__main__":
    main()
```

### 4.3 Individual RL Training Scripts

**Uses**: `rllm.trainer.agent_trainer.AgentTrainer` and `rllm.data.dataset.DatasetRegistry`

**Location**: `train_orchestrator_rl.py`

```python
#!/usr/bin/env python3
"""
RL Training for Orchestrator Agent using rllm framework
Handles both question generation and answer synthesis modes
"""

import hydra
from rllm.trainer.agent_trainer import AgentTrainer
from rllm.data.dataset import DatasetRegistry
from rllm.environments.base.single_turn_env import SingleTurnEnvironment

from agents.orchestrator_agent import OrchestratorAgent
from rewards.orchestrator_reward import orchestrator_reward_fn


def load_schema():
    """Load KG schema from file"""
    import json
    from pathlib import Path
    schema_path = Path(__file__).parent / "PankBaseAgent/text_to_cypher/data/input/kg_schema.json"
    with open(schema_path) as f:
        return json.load(f)


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    # Load dataset (registered during training orchestration)
    train_dataset = DatasetRegistry.load_dataset(config.data.train_files, "train")
    
    # Agent arguments
    agent_args = {
        "schema": load_schema(),
        "mode": "synthesis"  # or "generation" depending on training phase
    }
    
    # Environment arguments
    env_args = {
        "reward_fn": orchestrator_reward_fn
    }
    
    # Create trainer using rllm framework
    trainer = AgentTrainer(
        agent_class=OrchestratorAgent,
        agent_args=agent_args,
        env_class=SingleTurnEnvironment,  # Orchestrator is single-turn per mode
        env_args=env_args,
        config=config,
        train_dataset=train_dataset,
        val_dataset=None
    )
    
    trainer.train()


if __name__ == "__main__":
    main()
```

**Location**: `train_cypher_rl.py`

```python
#!/usr/bin/env python3
"""
RL Training for Cypher Generator Agent using rllm framework
Multi-step KG navigation with autonomous stopping
"""

import hydra
from rllm.trainer.agent_trainer import AgentTrainer
from rllm.data.dataset import DatasetRegistry

from agents.cypher_generator_agent import MultiStepCypherAgent
from environments.graph_reasoning_env import GraphReasoningEnvironment
from rewards.cypher_reward import cypher_generator_reward_fn


def load_schema():
    """Load KG schema from file"""
    import json
    from pathlib import Path
    schema_path = Path(__file__).parent / "PankBaseAgent/text_to_cypher/data/input/kg_schema.json"
    with open(schema_path) as f:
        return json.load(f)


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    # Load dataset (registered during training orchestration)
    train_dataset = DatasetRegistry.load_dataset(config.data.train_files, "train")
    
    # Agent arguments
    agent_args = {
        "schema": load_schema(),
        "max_steps": 5,
        "experience_buffer_size": 100
    }
    
    # Environment arguments
    env_args = {
        "reward_fn": cypher_generator_reward_fn,
        "max_turns": 5,
        "api_url": "https://nzi5e9mb0f.execute-api.us-east-1.amazonaws.com/development/pank2-neo4j-api-development"
    }
    
    # Create trainer using rllm framework
    trainer = AgentTrainer(
        agent_class=MultiStepCypherAgent,
        agent_args=agent_args,
        env_class=GraphReasoningEnvironment,  # Multi-turn environment
        env_args=env_args,
        config=config,
        train_dataset=train_dataset,
        val_dataset=None
    )
    
    trainer.train()


if __name__ == "__main__":
    main()
```

---

## Phase 5: Configuration & Utilities (Days 15-16)

### 5.1 PPO Training Config

**Location**: `config/ppo_collaborative.yaml`

```yaml
# PPO Configuration for Collaborative Training

data:
  max_prompt_length: 3072
  max_response_length: 1024  # Longer for answer synthesis
  train_batch_size: 256  # Smaller for collaborative training

actor_rollout_ref:
  model:
    lora_rank: 32
    lora_alpha: 16
    enable_gradient_checkpointing: True
  
  actor:
    ppo_mini_batch_size: 64
    ppo_micro_batch_size_per_gpu: 4
    ppo_epochs: 4
    optim:
      lr: 5e-7
      weight_decay: 0.01
  
  rollout:
    name: vllm
    temperature: 0.7
    top_p: 0.9
    gpu_memory_utilization: 0.6
    max_tokens: 1024

agent:
  # For Orchestrator (single-turn per mode)
  max_steps: 1
  
  # For Cypher Generator (multi-step)
  # max_steps: 5
  # use_stepwise_advantage: True

trainer:
  n_gpus_per_node: 4
  total_epochs: 1
  save_freq: 1
  eval_freq: 1
  log_freq: 10

reward:
  normalize: True
  clip_range: 10.0
  advantage_normalization: True
```

### 5.2 Helper Utilities

**Location**: `utils/inference_utils.py`

```python
"""Inference utilities for batch generation"""

def load_orchestrator_for_inference(checkpoint, mode='synthesis'):
    """Load Orchestrator agent for inference"""
    from agents.orchestrator_agent import OrchestratorAgent
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    model = AutoModelForCausalLM.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    
    agent = OrchestratorAgent(schema=load_schema(), mode=mode)
    agent.model = model
    agent.tokenizer = tokenizer
    
    return agent


def load_cypher_agent_for_inference(checkpoint):
    """Load Cypher Generator agent for inference"""
    from agents.cypher_generator_agent import MultiStepCypherAgent
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    model = AutoModelForCausalLM.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    
    agent = MultiStepCypherAgent(schema=load_schema(), max_steps=5)
    agent.model = model
    agent.tokenizer = tokenizer
    
    return agent


def batch_generate(agent, prompts, batch_size=32):
    """Batch generation for efficiency"""
    results = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]
        outputs = agent.generate_batch(batch)
        results.extend(outputs)
    return results
```

**Location**: `utils/dataset_utils.py`

```python
"""Dataset creation utilities"""

from rllm.data import Dataset

def create_orchestrator_dataset(episodes):
    """
    Create rLLM dataset for Orchestrator training
    Handles both generation and synthesis modes
    """
    examples = []
    
    for episode in episodes:
        if episode['mode'] == 'generation':
            example = {
                'prompt': episode['prompt'],
                'response': episode['question'],
                'reward': episode['reward']
            }
        elif episode['mode'] == 'synthesis':
            example = {
                'prompt': episode['synthesis_prompt'],
                'response': episode['answer'],
                'reward': episode['reward']
            }
        
        examples.append(example)
    
    return Dataset(examples)


def create_cypher_dataset(episodes):
    """
    Create rLLM dataset for Cypher Generator training
    Multi-turn format with trajectory
    """
    examples = []
    
    for episode in episodes:
        # Each step in the trajectory becomes a training example
        for step_idx, step in enumerate(episode['cypher_trajectory']):
            example = {
                'prompt': step['prompt'],
                'response': step['query'],
                'reward': episode['reward'],  # Full episode reward
                'step_reward': step.get('step_reward', 0.0),
                'is_final_step': (step_idx == len(episode['cypher_trajectory']) - 1)
            }
            examples.append(example)
    
    return Dataset(examples)
```

**Location**: `utils/metrics_utils.py`

```python
"""Metrics tracking and visualization"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def save_metrics(epoch, stage, metrics):
    """Save metrics to JSONL"""
    metrics_file = Path("logs/training_metrics.jsonl")
    metrics_file.parent.mkdir(exist_ok=True)
    
    record = {
        'epoch': epoch,
        'stage': stage,
        'timestamp': pd.Timestamp.now().isoformat(),
        **metrics
    }
    
    with open(metrics_file, 'a') as f:
        f.write(json.dumps(record) + '\n')


def plot_training_curves(metrics_file="logs/training_metrics.jsonl"):
    """Plot training progress"""
    df = pd.read_json(metrics_file, lines=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Success rate
    axes[0, 0].plot(df['epoch'], df['success_rate'])
    axes[0, 0].set_title('Success Rate Over Time')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Success Rate')
    
    # Rewards
    axes[0, 1].plot(df['epoch'], df['avg_orchestrator_synth_reward'], label='Orchestrator')
    axes[0, 1].plot(df['epoch'], df['avg_cypher_reward'], label='Cypher')
    axes[0, 1].set_title('Agent Rewards')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Reward')
    axes[0, 1].legend()
    
    # External judge score
    axes[1, 0].plot(df['epoch'], df['avg_external_judge_score'])
    axes[1, 0].set_title('External Judge Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    
    # Curriculum stage
    stage_map = {'easy': 0, 'medium': 1, 'hard': 2}
    df['stage_num'] = df['stage'].map(stage_map)
    axes[1, 1].plot(df['epoch'], df['stage_num'])
    axes[1, 1].set_title('Curriculum Progression')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Stage')
    axes[1, 1].set_yticks([0, 1, 2])
    axes[1, 1].set_yticklabels(['Easy', 'Medium', 'Hard'])
    
    plt.tight_layout()
    plt.savefig('logs/training_curves.png')
    print("📊 Training curves saved to logs/training_curves.png")


def compute_diversity(questions):
    """Compute diversity metrics for generated questions"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    if len(questions) < 2:
        return 1.0
    
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(questions)
    similarities = cosine_similarity(tfidf)
    
    # Average pairwise similarity (lower = more diverse)
    avg_similarity = (similarities.sum() - len(questions)) / (len(questions) * (len(questions) - 1))
    diversity = 1.0 - avg_similarity
    
    return diversity
```

---

## Phase 6: Testing & Validation (Days 17-18)

### 6.1 Unit Tests

**Location**: `tests/test_agents.py`

```python
"""Unit tests for agent implementations"""

def test_orchestrator_question_generation():
    """Test Orchestrator can generate questions"""
    agent = OrchestratorAgent(schema=load_schema(), mode='generation')
    agent.update_from_env({'difficulty': 'easy'})
    question = agent.generate()
    assert isinstance(question, str)
    assert len(question) > 10


def test_orchestrator_answer_synthesis():
    """Test Orchestrator can synthesize answers"""
    agent = OrchestratorAgent(schema=load_schema(), mode='synthesis')
    agent.update_from_env({
        'question': 'What genes interact with INS?',
        'retrieved_data': [{'query': '...', 'result': '...'}]
    })
    answer = agent.generate()
    assert isinstance(answer, str)


def test_cypher_multi_step():
    """Test Cypher Generator multi-step exploration"""
    agent = MultiStepCypherAgent(schema=load_schema(), max_steps=5)
    agent.reset()
    
    # Simulate multi-step
    for i in range(3):
        agent.update_from_env({'question': 'Test question'})
        cypher = agent.generate()
        assert isinstance(cypher, str)
        if agent.should_stop():
            break
    
    assert len(agent.query_history) > 0
```

**Location**: `tests/test_rewards.py`

```python
"""Unit tests for reward functions"""

def test_orchestrator_reward():
    """Test Orchestrator reward computation"""
    episode = {
        'mode': 'synthesis',
        'question': 'Test',
        'answer': 'Answer',
        'self_eval_score': 0.8,
        'external_judge_score': 0.75,
        'cypher_quality_score': 0.7
    }
    
    reward = orchestrator_reward_fn(episode)
    assert 0.0 <= reward.reward <= 1.0


def test_cypher_reward():
    """Test Cypher Generator reward computation"""
    episode = {
        'question': 'Test',
        'cypher_trajectory': [
            {'query': '...', 'success': True, 'has_data': True}
        ],
        'external_judge_score': 0.8,
        'num_steps': 2
    }
    
    reward = cypher_generator_reward_fn(episode)
    assert 0.0 <= reward.reward <= 1.0
```

### 6.2 Integration Test

**Location**: `test_collaborative_pipeline.py`

```python
"""Integration test for full collaborative system"""

def test_full_pipeline():
    """Test complete pipeline with mini dataset"""
    
    # Use small test dataset
    questions = [
        "What genes interact with INS?",
        "Find SNPs associated with type 1 diabetes",
        "What is the expression level of GCG in beta cells?"
    ]
    
    # Initialize components
    orchestrator = OrchestratorAgent(schema=load_schema())
    cypher_agent = MultiStepCypherAgent(schema=load_schema())
    env = GraphReasoningEnvironment(api_url=TEST_API_URL)
    judge = LLMJudge()
    
    # Run episodes
    for question in questions:
        episode = run_collaborative_episode(
            question=question,
            orchestrator=orchestrator,
            cypher_agent=cypher_agent,
            env=env,
            max_turns=3
        )
        
        # Verify structure
        assert 'cypher_trajectory' in episode
        assert 'final_answer' in episode
        assert len(episode['cypher_trajectory']) > 0
        
        # Verify answer quality
        judge_result = judge.evaluate_answer(question, episode['final_answer'])
        print(f"Question: {question}")
        print(f"Answer: {episode['final_answer']}")
        print(f"Judge score: {judge_result['overall_score']:.2f}\n")


if __name__ == "__main__":
    test_full_pipeline()
```

### 6.3 Launch Full Training

**Location**: `scripts/launch_training.sh`

```bash
#!/bin/bash
# Launch full collaborative training

# Step 1: Start vLLM judge server
echo "🚀 Starting LLM Judge server..."
bash scripts/start_judge_server.sh &
JUDGE_PID=$!

# Wait for server to be ready
sleep 30

# Step 2: Start training
echo "🎓 Starting collaborative training..."
python train_collaborative_system.py

# Cleanup
echo "🧹 Cleaning up..."
kill $JUDGE_PID
```

**Monitor training**:

```bash
# Terminal 1: Watch GPU usage
watch -n 1 nvidia-smi

# Terminal 2: Monitor logs
tail -f logs/training_metrics.jsonl

# Terminal 3: TensorBoard
tensorboard --logdir checkpoints/ --port 6006

# Terminal 4: Plot curves
python -c "from utils.metrics_utils import plot_training_curves; plot_training_curves()"
```

---

## Expected Timeline

- **Days 1-2**: Data & Setup ✅ **COMPLETED**
- **Days 3-4**: SFT Training ✅ **COMPLETED**
- **Days 5-7**: Agent implementations (Orchestrator + Cypher Generator)
- **Days 8-10**: Reward functions (collaborative rewards)
- **Days 11-14**: Training orchestration (curriculum + main loop)
- **Days 15-16**: Config and utilities
- **Days 17-18**: Testing and validation
- **Days 19-40**: Full RL training (~3 weeks)
  - Easy stage: ~1 week
  - Medium stage: ~1 week
  - Hard stage: ~1 week

**Total**: ~6 weeks from current point to fully trained collaborative system

---

## Key Files Structure

```
examples/PanKLLM_RL_post-training/
├── agents/
│   ├── orchestrator_agent.py          # Multi-role coordinator
│   └── cypher_generator_agent.py      # Multi-step KG navigator
│
├── environments/
│   ├── graph_reasoning_env.py         # Multi-turn KG exploration
│   └── orchestrator_env.py            # Orchestrator environment wrapper
│
├── rewards/
│   ├── llm_judge.py                   # External LLM evaluation
│   ├── orchestrator_reward.py         # Orchestrator reward function
│   └── cypher_reward.py               # Cypher Generator reward function
│
├── training/
│   └── curriculum.py                  # Curriculum manager
│
├── utils/
│   ├── inference_utils.py             # Batch inference helpers
│   ├── dataset_utils.py               # Dataset creation
│   └── metrics_utils.py               # Metrics tracking
│
├── config/
│   └── ppo_collaborative.yaml         # PPO configuration
│
├── scripts/
│   ├── start_judge_server.sh          # Start vLLM judge
│   └── launch_training.sh             # Launch full training
│
├── tests/
│   ├── test_agents.py                 # Agent unit tests
│   ├── test_rewards.py                # Reward unit tests
│   └── test_collaborative_pipeline.py # Integration test
│
├── train_collaborative_system.py      # Main training script
├── train_orchestrator_rl.py           # Orchestrator RL training
├── train_cypher_rl.py                 # Cypher Generator RL training
│
├── sft_data/                          # ✅ Already created
│   ├── text2cypher_train.parquet
│   └── text2cypher_val.parquet
│
├── models/                            # ✅ Already downloaded
│   ├── qwen2.5-coder-14b/
│   └── qwen2.5-14b/
│
└── outputs/                           # ✅ SFT checkpoint ready
    └── text2cypher_sft/
        └── checkpoint_epoch_3/
```

---

## Key Design Principles

1. **Collaborative not Competitive**: Both agents share similar reward signals based on final answer quality

2. **Clear Division of Labor**:
   - Orchestrator: Thinks (questions, synthesis, evaluation)
   - Cypher Generator: Acts (KG navigation via Cypher)

3. **Autonomous Stopping**: Cypher Generator learns when to stop exploring (DONE signal)

4. **Multi-Role Orchestrator**: One agent handles question generation, answer synthesis, and self-evaluation

5. **Curriculum Learning**: Progressive difficulty (easy → medium → hard) based on joint performance

6. **End-to-End Optimization**: Reward based on final answer quality, not intermediate steps

7. **Tour Guide Philosophy**: Orchestrator generates questions to help Cypher Generator explore the database

8. **Expanding Answerable Region**: Training goal is to maximize the set of questions the system can successfully answer

---

## Next Steps

1. **Implement agents** (Phase 2): Start with `MultiStepCypherAgent` and `OrchestratorAgent`
2. **Implement experience buffer** (Phase 2.5): Build pattern extraction and rule learning
3. **Implement rewards** (Phase 3): Focus on collaborative reward structure with execution time
4. **Build orchestration** (Phase 4): Create main training loop
5. **Test integration** (Phase 6): Verify all components work together
6. **Launch training** (Phase 6): Run full collaborative RL training

---

## Key Design Innovations

### 1. **Experience Buffer for Continuous Learning**
- Automatically extracts patterns from high-reward episodes
- Tracks fast query structures (< 200ms execution time)
- Maintains frequency and reward statistics
- Provides context-aware rule retrieval
- Enables cross-episode learning without explicit supervision

### 2. **Execution Time as Reward Component**
- 15% of Cypher Generator reward based on query speed
- Exponential decay scoring: fast queries (< 200ms) get high scores
- Implicit learning: Reward signal shapes preference for efficient queries
- Explicit feedback: Prompt includes execution time with visual indicators (⚡⏱️🐌)

### 3. **Dynamic Prompt Construction**
- Token budget management (3072 tokens for 14B model)
- Priority-based information inclusion:
  - System rules: 200 tokens (fixed)
  - Learned rules: 150 tokens (top 5 relevant)
  - Schema: 800 tokens (filtered by relevance)
  - History: 1400 tokens (compressed, recent steps detailed)
- Schema filtering reduces 5000 tokens → 800 tokens
- History compression maintains context while saving space

### 4. **Prompt vs Reward Division**
**Prompt (Explicit Rules)**:
- Syntax constraints (must follow)
- Output format (parsing requirement)
- Stopping mechanism (how to signal DONE)
- Performance hints (from learned patterns)

**Reward (Implicit Learning)**:
- Query speed preferences (faster = better)
- Data quality judgment (useful vs not useful)
- Stopping timing (when is enough enough)
- Exploration strategy (systematic vs random)

### 5. **Collaborative Reward Structure**
Both agents share answer quality signal but with different emphases:
- Cypher Generator: 40% answer + 30% correctness + 15% efficiency + 15% speed
- Orchestrator: 60% answer + 20% calibration + 20% data utilization

---

**Ready to start implementation!** 🚀
