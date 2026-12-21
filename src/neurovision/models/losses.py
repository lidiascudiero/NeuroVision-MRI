from torch.nn.functional import binary_cross_entropy_with_logits


def objective(logits, target):
    z = logits.float()
    p = z.sigmoid()
    dims = (2, 3, 4)
    dice = (2 * (p * target).sum(dims) + 1e-5) / ((p + target).sum(dims) + 1e-5)
    return 1 - dice.mean() + binary_cross_entropy_with_logits(z, target)
