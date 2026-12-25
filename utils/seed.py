import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Cố định seed để tái lập kết quả thực nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
