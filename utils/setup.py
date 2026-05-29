import numpy as np
import random
import torch
import logging

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_batch(batch, device):

    qids = batch["ids"]                                 # [B] on CPU ok
    q_embs = batch["question_embs"].to(device)                 # [B, D]
    #paths_embs = batch["paths_embs"].to(device)              # [B, P, L, D]
    paths_rel_ids = batch["paths_rel_ids"].to(device)        # [B, P, L]
    paths_step_masks = batch["paths_step_masks"].to(device)  # [B, P, L]
    num_paths = batch["num_paths"]                           # [B] on CPU ok

    pos_batch_ids = batch["pos_batch_ids"].to(device)        # [M]
    pos_path_indices = batch["pos_path_indices"].to(device)  # [M]
    pos_path_bag_ids = batch["pos_path_bag_ids"].to(device)  # [M]
    num_bags = batch["num_bags"].to(device)              # [B]

    return qids, q_embs, paths_rel_ids, paths_step_masks, pos_batch_ids, pos_path_indices, pos_path_bag_ids, num_bags, num_paths


def create_logger(log_file_path=None, console=True):
    logger = logging.getLogger(__name__)
    logger.handlers.clear()
    logger.propagate = False

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    if log_file_path is not None:
        file_handler = logging.FileHandler(log_file_path, mode='w')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        return logger

    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.CRITICAL + 1)
    return logger

