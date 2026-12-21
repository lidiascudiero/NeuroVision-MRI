import numpy as np


def normalize(data):
    out = np.zeros_like(data, dtype=np.float32)
    for c in range(data.shape[-1]):
        channel = data[..., c]
        keep = channel != 0
        values = channel[keep]
        if not values.size or not np.isfinite(values).all() or values.std() < 1e-6:
            raise ValueError(f"Empty, constant or non-finite channel {c}")
        out[..., c][keep] = (values - values.mean()) / values.std()
    return out


def patch_sample(x, y, brain, cfg, rng, augment=True):
    size = np.array(cfg["patch"])
    positive = not augment or rng.random() < cfg["positive_center_probability"]
    available = np.flatnonzero(y[0] if positive else brain & ~y[0])
    if not len(available):
        available = np.flatnonzero(brain)
    point = np.unravel_index(rng.choice(available), brain.shape)
    start = np.clip(point - size // 2, 0, np.array(brain.shape) - size)
    region = (slice(None), *(slice(i, i + n) for i, n in zip(start, size, strict=False)))
    x, y = x[region].copy(), y[region].astype(np.float32)
    if augment:
        for axis in (1, 2, 3):
            if rng.random() < 0.5:
                x, y = np.flip(x, axis), np.flip(y, axis)
        x = x * rng.uniform(0.9, 1.1) + (x != 0) * np.float32(rng.uniform(-0.1, 0.1))
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y)
