import os
import random
import torch
import numpy as np

def init_seed_gpu_in_torch(
        random_state: int, 
        gpus: str = 'cuda:0', 
        verbose: bool = True) -> torch.device:
    """
    Initialize a random seed and gpu device.
    :param random_state: random seed.
    :param gpus: gpu device number. (ex) 'cpu' or 'cuda:0' or 'mps' for Mac.
    :param verbose: summary information display.
    :return: torch device.
    """
    os.environ['PYTHONHASHSEED'] = str(random_state)
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    random.seed(random_state)

    device = torch.device(gpus)

    if 'cuda' in gpus:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICE'] = gpus
        torch.cuda.manual_seed(random_state)
        torch.cuda.manual_seed_all(random_state)        # if use multi-GPU
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if verbose:
        print('* Device: {}\n'.format(device))
    return device

