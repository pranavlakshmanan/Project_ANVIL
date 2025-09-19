import torch
import time

# Check GPU setup
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"Device name: {torch.cuda.get_device_name(0)}")
print(f"Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Performance comparison
def benchmark_matmul(size=1000, device='cpu'):
    x = torch.randn(size, size, device=device)
    y = torch.randn(size, size, device=device)
    
    # Warm up
    for _ in range(3):
        _ = torch.matmul(x, y)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    start = time.time()
    result = torch.matmul(x, y)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    end = time.time()
    return end - start

# Run benchmarks
cpu_time = benchmark_matmul(device='cpu')
gpu_time = benchmark_matmul(device='cuda')

print(f"\nPerformance comparison (1000x1000 matrix multiplication):")
print(f"CPU time: {cpu_time:.4f}s")
print(f"GPU time: {gpu_time:.4f}s")
print(f"GPU speedup: {cpu_time/gpu_time:.1f}x")

# Memory usage
if torch.cuda.is_available():
    print(f"\nGPU memory allocated: {torch.cuda.memory_allocated()/1e6:.1f} MB")
    print(f"GPU memory cached: {torch.cuda.memory_reserved()/1e6:.1f} MB")