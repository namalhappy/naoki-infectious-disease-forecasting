"""Step 00: capture reproducible Python and GPU details (PyTorch optional)."""
import platform
import sys
import importlib

print('Python:', sys.version.replace('\n', ' '))
print('OS:', platform.platform())
for name in ('numpy','pandas','statsmodels','torch'):
    try:
        mod=importlib.import_module(name)
        print(f'{name}: {mod.__version__}')
        if name=='torch':
            print('PyTorch CUDA runtime:', mod.version.cuda)
            print('GPU available:', mod.cuda.is_available())
            if mod.cuda.is_available():
                for i in range(mod.cuda.device_count()):
                    print(f'GPU {i}: {mod.cuda.get_device_name(i)}')
                    print('Compute capability:',mod.cuda.get_device_capability(i))
    except ImportError:
        print(f'{name}: NOT installed')
