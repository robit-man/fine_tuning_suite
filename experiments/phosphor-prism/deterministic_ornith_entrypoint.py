"""Run the same native Ornith proof/fit with deterministic CUDA operations."""

import os
import runpy
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch

torch.use_deterministic_algorithms(True)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name='__main__')
