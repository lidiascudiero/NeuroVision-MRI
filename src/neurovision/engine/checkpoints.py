import random

import numpy as np
import torch

from ..provenance import read


def rng_state():
    kind, keys, pos, gauss, cache = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, gauss, cache),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"][: torch.cuda.device_count()])


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load(run, name):
    ck = torch.load(run / "checkpoints" / name, map_location="cpu", weights_only=True)
    if ck["identity"] != read(run / "identity.json"):
        raise ValueError("Incompatible checkpoint identity")
    return ck
