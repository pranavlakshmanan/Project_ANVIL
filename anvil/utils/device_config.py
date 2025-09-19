"""
Device configuration for ANVIL - ensures CPU-only operation when GPU not available
"""

import torch
import os
import warnings

# Global device policy
_FORCE_CPU = False
_DEVICE = None


def set_device_policy(force_cpu=False):
    """
    Set global device policy for ANVIL
    
    Args:
        force_cpu: If True, force CPU usage even if GPU is available
    """
    global _FORCE_CPU, _DEVICE
    _FORCE_CPU = force_cpu
    _DEVICE = None  # Reset cached device
    
    if force_cpu:
        # Force CPU usage
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        print("🔧 ANVIL configured for CPU-only operation")
    
    # Disable MPS on macOS if requested
    if force_cpu and hasattr(torch.backends, 'mps'):
        torch.backends.mps.is_available = lambda: False


def get_device():
    """
    Get the appropriate device for ANVIL computations
    
    Returns:
        torch.device: The device to use (cpu, cuda, or mps)
    """
    global _DEVICE
    
    if _DEVICE is not None:
        return _DEVICE
    
    if _FORCE_CPU:
        _DEVICE = torch.device('cpu')
        return _DEVICE
    
    # Check for CUDA availability
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"🚀 GPU detected: {device_name}")
        _DEVICE = torch.device('cuda')
        return _DEVICE
    
    # Check for MPS (Apple Silicon) availability
    if hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("🍎 Apple Silicon MPS detected")
        _DEVICE = torch.device('mps')
        return _DEVICE
    
    # Fallback to CPU
    print("💻 Using CPU for computations")
    _DEVICE = torch.device('cpu')
    return _DEVICE


def configure_torch_cpu():
    """Configure PyTorch for optimal CPU performance"""
    # Set number of threads for CPU operations
    num_threads = min(4, torch.get_num_threads())  # Don't use too many threads
    torch.set_num_threads(num_threads)
    
    # Disable oneDNN if causing issues
    try:
        torch.backends.mkldnn.enabled = True  # Usually helps with CPU performance
    except:
        pass
    
    print(f"🔧 PyTorch configured for CPU with {num_threads} threads")


def tensor_to_device(tensor, device=None):
    """
    Move tensor to appropriate device
    
    Args:
        tensor: PyTorch tensor
        device: Target device (if None, uses get_device())
        
    Returns:
        Tensor on the target device
    """
    if device is None:
        device = get_device()
    
    if isinstance(tensor, torch.Tensor):
        return tensor.to(device)
    elif isinstance(tensor, (list, tuple)):
        return type(tensor)(tensor_to_device(t, device) for t in tensor)
    elif isinstance(tensor, dict):
        return {k: tensor_to_device(v, device) for k, v in tensor.items()}
    else:
        return tensor


def check_dependencies():
    """Check if all required dependencies are properly installed"""
    dependencies = {
        'torch': torch,
        'numpy': None,
        'scipy': None,
        'matplotlib': None,
        'opencv-python': None
    }
    
    missing = []
    
    # Check torch
    if torch.__version__:
        print(f"✅ PyTorch {torch.__version__} {'(CPU-only)' if '+cpu' in torch.__version__ else ''}")
    
    # Check other dependencies
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
    except ImportError:
        missing.append('numpy')
    
    try:
        import scipy
        print(f"✅ SciPy {scipy.__version__}")
    except ImportError:
        missing.append('scipy')
    
    try:
        import matplotlib
        print(f"✅ Matplotlib {matplotlib.__version__}")
    except ImportError:
        missing.append('matplotlib')
    
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
    except ImportError:
        missing.append('opencv-python')
    
    try:
        import gym
        print(f"✅ Gym {gym.__version__}")
    except ImportError:
        missing.append('gym')
    
    try:
        import minigrid
        print(f"✅ MiniGrid available")
    except ImportError:
        missing.append('minigrid')
    
    if missing:
        print(f"❌ Missing dependencies: {', '.join(missing)}")
        print("Install with: conda activate anvil && pip install " + " ".join(missing))
        return False
    
    return True


# Initialize device configuration
def init_anvil_device():
    """Initialize ANVIL device configuration"""
    print("🔧 Initializing ANVIL device configuration...")
    
    # Check if we should force CPU
    force_cpu = os.environ.get('ANVIL_FORCE_CPU', 'false').lower() == 'true'
    if force_cpu:
        set_device_policy(force_cpu=True)
    
    device = get_device()
    
    if device.type == 'cpu':
        configure_torch_cpu()
    
    # Check dependencies
    deps_ok = check_dependencies()
    
    if deps_ok:
        print(f"✅ ANVIL device configuration complete - using {device}")
    else:
        print("⚠️  Some dependencies are missing - ANVIL may not work correctly")
    
    return device


# Auto-initialize when module is imported
_ANVIL_DEVICE = None

def ensure_device_initialized():
    """Ensure device is initialized (call this before using ANVIL)"""
    global _ANVIL_DEVICE
    if _ANVIL_DEVICE is None:
        _ANVIL_DEVICE = init_anvil_device()
    return _ANVIL_DEVICE