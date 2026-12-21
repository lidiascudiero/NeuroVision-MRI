"""Epoch-boundary resume with deterministic per-case augmentation."""

import random
import time

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import cases, checked, dataset_path
from ..data.dataset import Patches, load_case
from ..data.transforms import patch_sample
from ..evaluation.evaluate import cohort
from ..evaluation.regions import REGIONS, regions
from ..models.losses import objective
from ..models.unet3d import build
from ..provenance import environment, read, record, table, write
from .checkpoints import load, restore_rng, rng_state, save
from .infer import autocast, device_for, predict


def validate(model, run, cfg, device):
    scores = [[] for _ in REGIONS]
    for row in cohort(run, "val"):
        _, _, pred = predict(model, run, row, cfg, device)
        truth = regions(np.asanyarray(nib.load(dataset_path(run) / row["label_path"]).dataobj))
        for values, p, r in zip(scores, pred, truth, strict=False):
            denom = p.sum() + r.sum()
            if denom:
                values.append(2 * int((p & r).sum()) / int(denom))
    return {key: float(np.mean(d)) if d else None for key, d in zip(REGIONS, scores, strict=False)}


def scaler_for(device):
    return torch.amp.GradScaler(
        "cuda", enabled=device == "cuda" and not torch.cuda.is_bf16_supported()
    )


def step(model, opt, scaler, x, y, device):
    opt.zero_grad(set_to_none=True)
    with autocast(device):
        logits = model(x)
        loss = objective(logits, y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss")
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.item(), logits.detach()


def overfit(run, cfg, device):
    model = build(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), **cfg["optimizer"])
    scaler = scaler_for(device)
    rng = np.random.default_rng(cfg["seed"])
    samples = [
        patch_sample(*load_case(run, r, True), cfg, rng, False) for r in cases(run, "train")[:2]
    ]
    losses, hits = [], [False, False]
    for i in range(cfg["overfit_steps"]):
        x, y = [torch.from_numpy(a[None]).to(device) for a in samples[i % 2]]
        loss, z = step(model, opt, scaler, x, y, device)
        hits[i % 2] = bool(((z[:, 0] > 0) & (y[:, 0] > 0)).any().item())
        losses.append(loss)
    ok = sum(losses[-2:]) < sum(losses[:2]) and all(hits)
    write(
        run / "overfit.json",
        dict(passed=ok, losses=losses, overlap=hits, synthetic=cfg["synthetic"]),
    )
    if not ok:
        raise RuntimeError("Two-case sanity check failed. Inspect overfit.json before training.")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(run, resume=False, device="auto", until=None, hours=None):
    cfg = checked(run)
    device = device_for(device)
    last = run / "checkpoints/last.pt"
    if (run / "freeze.json").exists():
        raise ValueError("Training is locked by freeze.json")
    if last.exists() != resume:
        raise ValueError(
            "Existing checkpoint requires explicit resume, or resume checkpoint missing"
        )
    start = time.monotonic()
    record(run, "resume" if resume else "train", device=device)
    write(run / "sessions" / (str(time.time_ns()) + ".json"), environment())
    seed_all(cfg["seed"])
    if not resume:
        overfit(run, cfg, device)
        seed_all(cfg["seed"])
    model = build(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), **cfg["optimizer"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    scaler = scaler_for(device)
    history, best, first = [], -1.0, 1
    if resume:
        ck = load(run, "last.pt")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if ck["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        history, best, first = ck["history"], ck["best"], ck["epoch"] + 1
        restore_rng(ck["rng"])
        del ck
        table(run / "history.csv", history)
    for epoch in range(first, min(until or cfg["epochs"], cfg["epochs"]) + 1):
        tic = time.monotonic()
        model.train()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        loader = DataLoader(
            Patches(run, cfg, epoch),
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=cfg["workers"],
            pin_memory=device == "cuda",
            generator=torch.Generator().manual_seed(cfg["seed"] + epoch),
        )
        losses = []
        lr = opt.param_groups[0]["lr"]
        for x, y in loader:
            loss, _ = step(
                model, opt, scaler, x.flatten(0, 1).to(device), y.flatten(0, 1).to(device), device
            )
            losses.append(loss)
        sched.step()
        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            lr=lr,
            train_s=time.monotonic() - tic,
            effective_batch=cfg["batch_size"] * cfg["crops_per_case"],
            **dict.fromkeys(REGIONS),
            val_s=0,
            synthetic=cfg["synthetic"],
        )
        improved = False
        if epoch % cfg["validate_every"] == 0 or epoch == cfg["epochs"]:
            scores = validate(model, run, cfg, device)
            row.update(scores, val_s=time.monotonic() - tic - row["train_s"])
            valid = [s for s in scores.values() if s is not None]
            if valid and np.mean(valid) > best:
                best, improved = float(np.mean(valid)), True
        row["vram_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else 0
        history.append(row)
        state = dict(
            model=model.state_dict(), identity=read(run / "identity.json"), epoch=epoch, best=best
        )
        if improved:
            save(last.with_name("best.pt"), state)
        save(
            last,
            dict(
                **state,
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                scaler=scaler.state_dict(),
                rng=rng_state(),
                history=history,
            ),
        )
        table(run / "history.csv", history)
        print(row, flush=True)
        if hours and time.monotonic() - start + (time.monotonic() - tic) * 1.25 >= hours * 3600:
            record(run, "session budget reached", epoch=epoch)
            break
    return history
