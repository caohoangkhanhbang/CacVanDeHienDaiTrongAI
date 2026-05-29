import torch
import torch.nn.functional as F


def _zero_like(x: torch.Tensor) -> torch.Tensor:
    # returns a differentiable 0 scalar on the same device/dtype
    return x.sum() * 0.0


def _get_sample_tensors(
    i: int,
    bag_scores_global: torch.Tensor,   # [sum(num_bags)]
    all_scores: torch.Tensor,          # [B, Pmax]
    pos_batch_ids: torch.Tensor,       # [M]
    pos_path_indices: torch.Tensor,    # [M]
    num_paths: torch.Tensor,           # [B]
    bag_offsets: torch.Tensor,         # [B]
    num_bags: torch.Tensor,            # [B]
):
    """
    Returns:
      all_i: [Pi]
      bag_i: [nb]  (filtered to valid > -1e9)
      pos_i: [K]   (filtered to [0, Pi))
    """
    device = all_scores.device

    Pi = int(num_paths[i].item())
    if Pi <= 0:
        return None

    off = int(bag_offsets[i].item())
    nb = int(num_bags[i].item())
    if nb <= 0:
        return None

    all_i = all_scores[i, :Pi]  # [Pi]
    bag_i = bag_scores_global[off:off + nb].to(device)  # [nb]

    bag_i = bag_i[bag_i > -1e9]
    if bag_i.numel() == 0:
        return None

    mask_i = (pos_batch_ids.to(device) == i)
    pos_i = pos_path_indices.to(device)[mask_i].long()
    if pos_i.numel() == 0:
        return None

    pos_i = pos_i[(pos_i >= 0) & (pos_i < Pi)]
    if pos_i.numel() == 0:
        return None

    return all_i, bag_i, pos_i


def bce_loss(
    bag_scores_global: torch.Tensor,
    all_scores: torch.Tensor,
    pos_batch_ids: torch.Tensor,
    pos_path_indices: torch.Tensor,
    num_paths: torch.Tensor,
    bag_offsets: torch.Tensor,
    num_bags: torch.Tensor,
    *,
    weighted: bool = False, 
    reduction: str = "mean",
):
    """
    Positives: bag logits (label=1)
    Negatives: non-positive path logits (label=0)

    If weighted=True, use class-balanced weights derived from:
      r = Npos / (Npos + Nneg)
      w_pos = 1 - r, w_neg = r
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction}")

    device = all_scores.device
    B = all_scores.size(0)

    bag_scores_global = bag_scores_global.to(device)
    total = _zero_like(all_scores)

    for i in range(B):
        got = _get_sample_tensors(
            i, bag_scores_global, all_scores,
            pos_batch_ids, pos_path_indices,
            num_paths, bag_offsets, num_bags
        )
        if got is None:
            continue
        all_i, bag_i, pos_i = got

        pos_mask = torch.zeros_like(all_i, dtype=torch.bool)
        pos_mask[pos_i] = True
        neg_scores = all_i[~pos_mask]  # [Nneg]

        # positive loss on bags
        pos_labels = torch.ones_like(bag_i, device=device)
        loss_pos = F.binary_cross_entropy_with_logits(bag_i, pos_labels, reduction="mean")

        # negative loss on paths
        if neg_scores.numel() == 0:
            loss_neg = _zero_like(all_scores)
        else:
            neg_labels = torch.zeros_like(neg_scores, device=device)
            loss_neg = F.binary_cross_entropy_with_logits(neg_scores, neg_labels, reduction="mean")

        if weighted and neg_scores.numel() > 0:
            n_pos = bag_i.numel()
            n_neg = neg_scores.numel()
            denom = float(n_pos + n_neg)
            r = n_pos / denom
            w_pos = 1.0 - r
            w_neg = r
            total = total + (w_pos * loss_pos + w_neg * loss_neg)
        else:
            total = total + (loss_pos + loss_neg)

    if reduction == "mean":
        return total / B
    return total