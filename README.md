# ANVIL: Adaptive Neuro-Symbolic World Model

## Overview

ANVIL (Adaptive Neuro-symbolic world model for eVery Intelligence tooL) is a research platform that combines **WorldCloner's rapid novelty adaptation** with **COSMOS's compositional generalization** to create a flexible experimentation framework for world model research.

## 🔬 Research Motivation

Current world models struggle with:
- **Rapid adaptation** to novel situations
- **Compositional understanding** of complex scenes  
- **Integration** of symbolic and neural representations
- **Systematic evaluation** across different novelty types

ANVIL addresses these challenges by implementing a hybrid system that:
- Uses **symbolic rules** for rapid adaptation (WorldCloner)
- Employs **object-centric representations** for compositional understanding (COSMOS)
- Combines both approaches in a unified **"Imagine & Adapt" loop**

## 🏗️ Architecture

### Core Components

#### 1. WorldCloner Framework
- **Symbolic World Model**: Rule representation as `<c_s, c_a, e>` tuples with Axis-Aligned Bounding Intervals (AABIs)
- **Rule Learning Algorithm**: Handles rule creation, relaxation, and collision resolution
- **Novelty Detection**: Tracks prediction failures and switches between exploitation/adaptation modes  
- **Imagination-Based Adaptation**: Post-novelty model simulation with mixed experience replay

#### 2. COSMOS Framework  
- **Slot-Based Autoencoder**: Entity extraction with Segment Anything + ResNet-18
- **Neurosymbolic Scene Encoding**: CLIP-based symbolic grounding with dual neural/symbolic representations
- **Action Attention Mechanism**: Permutation-equivariant action-slot alignment
- **Modular Transition Model**: Neural Production Systems with O(kl + k) runtime optimization

#### 3. ANVIL Hybrid System
- **Hybrid Rules**: Format `<P_symbolic, P_AABI, a, e>` combining discrete and geometric preconditions
- **Imagine & Adapt Loop**: COSMOS imagination → WorldCloner adaptation on failure → hypothesis testing
- **Multi-level Grounding**: Foundation model + direct feature extraction for robust symbol grounding

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/your-org/Project_ANVIL.git
cd Project_ANVIL
pip install -e .
```

### Basic Usage

```python
from anvil import ANVILAgent
from anvil.environments import ANVILMiniGridWrapper
from anvil.environments.novelty_injection import NoveltyInjector

# Create environment with novelty injection
env = ANVILMiniGridWrapper("MiniGrid-Empty-8x8-v0")
novelty_injector = NoveltyInjector()

# Setup novelty events
novelty_injector.add_novelty_from_template(
    "key_color_change", 
    trigger_step=100,
    old_color="blue", 
    new_color="red"
)

# Initialize ANVIL agent
agent = ANVILAgent(config_path="config/default.yaml")

# Training loop
for episode in range(num_episodes):
    obs = env.reset()
    done = False
    
    while not done:
        action = agent.act(obs)
        next_obs, reward, done, info = env.step(action)
        
        # ANVIL learning step
        agent.learn(obs, action, next_obs, reward, done)
        
        # Novelty injection
        novelty_injector.step(env)
        
        obs = next_obs
```

### Running the Example

```bash
python examples/anvil_minigrid_example.py
```

## 📁 Project Structure

```
anvil/
├── worldcloner/                 # WorldCloner implementation
│   ├── symbolic_world_model.py  # Rule-based world representation
│   ├── rule_learning.py         # Algorithm 1: Rule learning
│   ├── novelty_detection.py     # Novelty detection system
│   └── imagination_adaptation.py # Algorithm 2: Imagination adaptation
├── cosmos/                      # COSMOS implementation  
│   ├── slot_autoencoder.py      # Slot attention mechanism
│   ├── symbolic_labeling.py     # CLIP-based symbol grounding
│   ├── action_attention.py      # Permutation-equivariant attention
│   └── modular_transition.py    # Neural production systems
├── anvil_hybrid/               # ANVIL hybrid system
│   ├── hybrid_rules.py         # Dual symbolic-geometric rules
│   ├── imagine_adapt_loop.py   # Core ANVIL loop
│   └── multi_level_grounding.py # Multi-modal symbol grounding
├── environments/               # Environment wrappers
│   ├── novgrid_wrapper.py      # MiniGrid integration
│   └── novelty_injection.py    # Systematic novelty testing
├── evaluation/                 # Evaluation framework
│   ├── metrics.py              # Performance metrics
│   └── baselines.py            # Baseline implementations
└── experiments/                # Experiment scripts
    ├── replication_studies.py  # Paper replication
    └── combination_tests.py    # ANVIL hybrid experiments
```

## 🧪 Experiments

### 1. Replication Studies
Reproduce key results from original papers:

```bash
python -m anvil.experiments.replication_studies --paper worldcloner --env novgrid
python -m anvil.experiments.replication_studies --paper cosmos --env blocks
```

### 2. ANVIL Hybrid Evaluation
Test combined system performance:

```bash
python -m anvil.experiments.combination_tests --novelty_type delta --adaptation_cycles 5
```

### 3. Novelty Types Supported
- **Delta**: Object property changes (key color, door locks)
- **Shortcut**: Blocked paths become available (lava traversal)  
- **Barrier**: Safe areas become dangerous (goal relocation)
- **Object Behavior**: Interaction rules change
- **Physics**: Physical dynamics modification
- **Reward**: Reward structure changes

## 📊 Evaluation Metrics

### Primary Metrics
- **Adaptive Efficiency**: Steps to reach 95% post-novelty performance
- **Asymptotic Performance**: Final performance vs random baseline  
- **Update Efficiency**: Policy updates required for adaptation
- **Equivariant MRR**: Permutation-aware mean reciprocal rank

### Usage

```python
from anvil.evaluation import ANVILMetrics

metrics = ANVILMetrics()
results = metrics.evaluate_adaptation(
    agent=anvil_agent,
    env=env, 
    novelty_injector=novelty_injector,
    episodes=100
)

print(f"Adaptive Efficiency: {results['adaptive_efficiency']}")
print(f"Asymptotic Performance: {results['asymptotic_performance']}")
```

## 🔧 Configuration

ANVIL uses Hydra for configuration management. Key parameters:

```yaml
# WorldCloner settings
worldcloner:
  novelty_threshold: 2
  max_rules: 1000
  imagination_mixing_ratio: 0.5

# COSMOS settings  
cosmos:
  num_slots: 8
  slot_dim: 64
  num_rules: 50

# ANVIL hybrid settings
anvil:
  hypothesis_testing_threshold: 0.1
  imagine_adapt_cycles: 5
```

Override parameters:
```bash
python train.py worldcloner.novelty_threshold=3 cosmos.num_slots=16
```

## 🎯 Key Features

✅ **Faithful Implementation**: Complete replication of WorldCloner and COSMOS algorithms  
✅ **Hybrid Integration**: Novel combination with systematic evaluation  
✅ **Modular Design**: Easy swapping of components for ablation studies  
✅ **Comprehensive Testing**: Multiple novelty types with statistical evaluation  
✅ **Extensible Framework**: Support for new environments and research directions  
✅ **Production Ready**: Clean, documented, and tested codebase

## 📚 Research Applications

### Immediate Research Questions
1. **Complementary Strengths**: Do WorldCloner + COSMOS outperform individual systems?
2. **Adaptation Speed**: How quickly can ANVIL recover from different novelty types?
3. **Generalization**: Does hybrid system generalize better to unseen environments?
4. **Scalability**: How does performance scale with object/attribute complexity?

### Extended Research Directions
- **Multi-novelty Scenarios**: Handling simultaneous conflicting rules
- **Noise Robustness**: Performance under corrupted symbolic labels  
- **Planning Integration**: Using world model for explicit planning
- **Real-world Transfer**: Application to robotics and embodied AI

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup
```bash
git clone https://github.com/your-org/Project_ANVIL.git
cd Project_ANVIL
pip install -e ".[dev]"
pre-commit install
```

### Running Tests
```bash
pytest tests/
python -m anvil.experiments.smoke_test
```

## 📄 Citation

If you use ANVIL in your research, please cite:

```bibtex
@software{anvil2024,
  title={ANVIL: Adaptive Neuro-Symbolic World Model},
  author={ANVIL Research Team},
  year={2024},
  url={https://github.com/your-org/Project_ANVIL}
}
```

## 📃 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- **WorldCloner**: Original novelty adaptation framework
- **COSMOS**: Compositional object-centric world modeling  
- **MiniGrid**: Gridworld environments for RL research
- **OpenAI CLIP**: Vision-language understanding

## 📞 Contact

- **Research Questions**: [research@anvil-ai.org](mailto:research@anvil-ai.org)
- **Technical Issues**: [GitHub Issues](https://github.com/your-org/Project_ANVIL/issues)
- **Collaboration**: [collaborate@anvil-ai.org](mailto:collaborate@anvil-ai.org)

---

**ANVIL**: *Where rapid adaptation meets compositional understanding* 🔨⚡# Project_Anvil_Lossfunk
# Project_ANVIL
