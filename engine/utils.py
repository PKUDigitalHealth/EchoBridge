"""训练辅助：日志、随机种子、原型类别频率。"""

import logging
import random

import numpy as np
import torch


def setup_logger(log_file='train.log'):
    logger = logging.getLogger('train_logger')
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    if logger.hasHandlers():
        logger.handlers.clear()

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dataset_uses_manifest(ds):
    if hasattr(ds, "use_manifest"):
        return bool(getattr(ds, "use_manifest"))
    base = getattr(ds, "dataset", None)
    return bool(getattr(base, "use_manifest", False))


def compute_prototype_pos_rate(dataset, num_prototypes):
    """训练集上每类正样本频率 [C]（CPU tensor）。"""
    n = len(dataset)
    if n == 0:
        return torch.ones(num_prototypes) / float(num_prototypes)
    s = torch.zeros(num_prototypes, dtype=torch.float32)
    for i in range(n):
        s += dataset[i]['prototype_label'].float().cpu()
    return s / float(n)
