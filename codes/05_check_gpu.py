"""Check PyTorch/CUDA/GPU on the user's actual computer."""
import platform
import torch
print('Python:', platform.python_version())
print('PyTorch:', torch.__version__)
print('PyTorch-compiled CUDA:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('CUDA GPU count:', torch.cuda.device_count())
if torch.cuda.is_available():
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        print(f'GPU {idx}: {props.name}; compute capability={props.major}.{props.minor}; VRAM={props.total_memory / 1024**3:.1f} GB')
    # Fail loudly if a GPU binary exists but cannot launch the kernel.
    print('CUDA matrix-multiply test:', (torch.randn(64,64,device='cuda') @ torch.randn(64,64,device='cuda')).mean().item())
