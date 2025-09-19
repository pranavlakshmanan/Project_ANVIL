#!/bin/bash

# ANVIL Environment Activation Script
echo "🚀 Activating ANVIL Environment..."

# Set up conda path
export PATH=$HOME/miniconda3/bin:$PATH

# Source conda
. $HOME/miniconda3/etc/profile.d/conda.sh

# Activate anvil environment
conda activate anvil

# Force CPU-only operation
export ANVIL_FORCE_CPU=true
export CUDA_VISIBLE_DEVICES=""

# Set PyTorch settings for CPU
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "✅ ANVIL environment activated!"
echo "🔧 Configured for CPU-only operation"
echo "📁 Working directory: $(pwd)"
echo "🐍 Python version: $(python --version)"
echo "🔥 PyTorch version: $(python -c 'import torch; print(torch.__version__)')"

# Test imports
echo "🧪 Testing imports..."
python -c "
import torch
import numpy as np
from anvil.utils.device_config import ensure_device_initialized, get_device

print('Testing ANVIL device configuration...')
device = ensure_device_initialized()
print(f'Device: {device}')
print('✅ All imports successful!')
"

echo ""
echo "🎯 Ready to run ANVIL experiments!"
echo "Try: python examples/anvil_minigrid_example.py"