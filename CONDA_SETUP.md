# ANVIL Conda Environment Setup

This guide helps you set up a dedicated conda environment for ANVIL with CPU-only PyTorch (automatically falls back to CPU when GPU not available).

## 🚀 Quick Setup

### 1. Activate the Pre-configured Environment

The ANVIL conda environment has been pre-created with all dependencies. Simply activate it:

```bash
# Activate the environment
source activate_anvil.sh
```

This script will:
- ✅ Activate the `anvil` conda environment  
- ✅ Configure CPU-only operation
- ✅ Set optimal PyTorch CPU settings
- ✅ Test all imports and device configuration

### 2. Run the Example

```bash
# Run the demo
python examples/anvil_minigrid_example.py
```

## 🔧 Manual Environment Setup

If you need to recreate the environment:

### Step 1: Install Miniconda (if needed)

```bash
# Download and install Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3

# Initialize conda
$HOME/miniconda3/bin/conda init bash
source ~/.bashrc
```

### Step 2: Create ANVIL Environment

```bash
# Create environment with Python 3.9
conda create -n anvil python=3.9 -y

# Activate environment
conda activate anvil

# Install CPU-only PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install scientific computing packages
pip install scipy scikit-learn matplotlib seaborn tqdm pyyaml opencv-python imageio

# Install RL and ML packages  
pip install gym minigrid stable-baselines3 transformers hydra-core omegaconf wandb tensorboard

# Install ANVIL in development mode
pip install -e .
```

## 🖥️ CPU-Only Configuration

ANVIL is configured to automatically use CPU when GPU is not available:

### Environment Variables
```bash
export ANVIL_FORCE_CPU=true      # Force CPU usage
export CUDA_VISIBLE_DEVICES=""   # Hide GPUs from PyTorch
export OMP_NUM_THREADS=4         # Optimize CPU performance
```

### Python Configuration
```python
from anvil.utils.device_config import set_device_policy, get_device

# Force CPU-only operation
set_device_policy(force_cpu=True)

# Get appropriate device (will be 'cpu')
device = get_device()
print(f"Using device: {device}")
```

## 📦 Installed Packages

The anvil environment includes:

### Core Dependencies
- **Python 3.9** - Base Python version
- **PyTorch 2.8.0+cpu** - CPU-only deep learning framework
- **NumPy 2.0.2** - Numerical computing
- **SciPy 1.13.1** - Scientific computing

### Machine Learning
- **scikit-learn 1.6.1** - Machine learning library
- **transformers 4.56.1** - Hugging Face transformers
- **stable-baselines3 2.7.0** - RL algorithms

### Environments
- **gym 0.26.2** - RL environment interface
- **minigrid 3.0.0** - Grid world environments
- **gymnasium 1.1.1** - Modern gym replacement

### Visualization & Logging
- **matplotlib 3.9.4** - Plotting
- **seaborn 0.13.2** - Statistical visualization
- **wandb 0.21.3** - Experiment tracking
- **tensorboard 2.20.0** - TensorBoard logging

### Configuration & Utils
- **hydra-core 1.3.2** - Configuration management
- **omegaconf 2.3.0** - Configuration framework
- **opencv-python 4.12.0** - Computer vision
- **tqdm 4.67.1** - Progress bars

## 🧪 Testing the Installation

### Test Basic Functionality
```bash
conda activate anvil
python -c "
import torch
import numpy as np
from anvil.utils.device_config import ensure_device_initialized

print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
device = ensure_device_initialized()
print('ANVIL device:', device)
"
```

### Test ANVIL Components
```bash
# Test individual components
python -c "
# Test device configuration
from anvil.utils.device_config import check_dependencies
check_dependencies()

# Test imports work
import anvil.worldcloner
import anvil.cosmos
print('✅ All ANVIL components imported successfully!')
"
```

### Run Full Example
```bash
python examples/anvil_minigrid_example.py
```

Expected output:
```
🔬 ANVIL EXPERIMENT: Adaptive World Modeling
============================================================
Initializing ANVIL System...
✅ ANVIL System initialized successfully!
🚨 NOVELTY INJECTED: Key color changed from blue to red!
✅ Experiment completed successfully!
🏆 ANVIL System Ready for Research!
```

## 🔍 Troubleshooting

### Import Errors
If you get import errors, reinstall ANVIL:
```bash
conda activate anvil
pip install -e . --force-reinstall
```

### PyTorch Issues
If PyTorch tries to use CUDA when you want CPU-only:
```bash
export ANVIL_FORCE_CPU=true
export CUDA_VISIBLE_DEVICES=""
```

### Performance Issues
For better CPU performance:
```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
```

### Dependency Conflicts
If there are version conflicts, recreate the environment:
```bash
conda deactivate
conda env remove -n anvil
# Then follow setup steps again
```

## 🎯 Next Steps

1. **Run Experiments**: Try different novelty types and environments
2. **Customize Components**: Modify WorldCloner or COSMOS parameters  
3. **Add New Environments**: Extend beyond MiniGrid
4. **Compare Baselines**: Implement and test against other methods
5. **Scale Up**: Test on more complex scenarios

## 📝 Environment Management

### List Environments
```bash
conda env list
```

### Activate/Deactivate  
```bash
conda activate anvil    # Activate
conda deactivate        # Deactivate
```

### Remove Environment
```bash
conda env remove -n anvil
```

### Export Environment
```bash
conda activate anvil
conda env export > anvil_environment.yml
```

The ANVIL conda environment is now ready for research! 🔬⚡