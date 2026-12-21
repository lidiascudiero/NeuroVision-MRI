import numpy as np


def error_map(pred, ref):
    p, r = pred.astype(bool), ref.astype(bool)
    result = np.select([p & r, p & ~r, r & ~p], [1, 2, 3], 0).astype("uint8")
    if not (
        np.array_equal((result == 1) | (result == 2), p)
        and np.array_equal((result == 1) | (result == 3), r)
    ):
        raise ValueError("Invalid error partition")
    return result
