import sys
import torch
import transformers
import pandas as pd

print("Python version:", sys.version)
print("PyTorch version:", torch.__version__)
print("Transformers version:", transformers.__version__)
print("Pandas version:", pd.__version__)
print("GPU available:", torch.cuda.is_available())
