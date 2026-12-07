"""Training loop for the two-head NN-MTP student."""
from __future__ import annotations

import copy
import os
import time

import numpy as np
import torch

from .loss import compute_loss, compute_task_losses, UncertaintyWeighting
from ..eval.metrics import evaluate


def train_student(model, train_loader, val_loader, device,
                  epochs=300, lr=0.005, energy_weight=1e-5, force_weight=10.0,
                  charge_weight=0.0, patience=40, log_every=5, min_delta=0.5, seed=42,
                  loss_balance="fixed", compile=False, save_best_charge_path=None,
                  checkpoint_path=None, checkpoint_every=5):
    """Train ``model``; early-stop on validation force MAE. Returns best state + history.

    ``loss_balance="fixed"`` uses the explicit weights (proven energy/force balance;
    set ``charge_weight>0`` to additionally distil per-atom charge).
    ``loss_balance="uncertainty"`` learns the task weights automatically
    (homoscedastic-uncertainty weighting, Kendall et al. 2018) — removes the manual
    energy<->charge weight tradeoff.

    ``compile=True`` wraps ``model`` with ``torch.compile`` for the training-loop
    forward/backward passes (falls back to eager with a warning on failure); the
    returned/checkpointed state always comes from the original, uncompiled
    ``model`` object. Off by default; not benchmarked here.

    Returns a dict with ``best_force_mae`` (headline checkpoint selector, unchanged
    logic) and, additionally, ``best_charge_mae`` (float or None — only tracked for
    charge-enabled models) and, when ``loss_balance="uncertainty"``, ``uw_state_dict``
    (the learned task log-variances, so the loss balance is regenerable). If
    ``save_best_charge_path`` is set, the best-charge-MAE state dict is also saved
    there as a standalone checkpoint.

    ``checkpoint_path``: every ``checkpoint_every`` epochs the full training state
    (model, optimizer, scheduler, uncertainty weights, best states, early-stop counters, history, epoch, torch / CUDA /
    numpy RNG) is written there; if the file exists at start and its config fingerprint matches, training resumes from it
    and continues exactly as an uninterrupted run would. The file
    is removed after a successful finish.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device).train()
    uw = None
    params = list(model.parameters())
    if loss_balance == "uncertainty":
        tasks = ["energy", "forces"] + (["charge"] if getattr(model, "use_charge", False) else [])
        uw = UncertaintyWeighting(tasks=tasks).to(device)
        params += list(uw.parameters())
    elif loss_balance != "fixed":
        raise ValueError(f"loss_balance must be 'fixed' or 'uncertainty', got {loss_balance!r}")
    opt = torch.optim.Adam(params, lr=lr)
    warmup = int(epochs * 0.2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / max(warmup, 1) if e < warmup
        else max(0.01, 1 - (e - warmup) / max(epochs - warmup, 1)))

    # train_model is what forward/backward runs through during the loop;
    # `model` itself is left untouched so state_dict()/checkpointing below is
    # always the plain (uncompiled) module, regardless of `compile`.
    train_model = model
    compile_probed = not compile
    if compile:
        try:
            train_model = torch.compile(model)
            print("  torch.compile enabled (probing on first step)", flush=True)
        except Exception as e:
            train_model = model
            compile_probed = True
            print(f"  torch.compile failed to wrap ({e!r}); falling back to eager mode",
                  flush=True)

    def _step(batch):
        opt.zero_grad()
        if uw is not None:
            loss = uw(compute_task_losses(train_model, batch, device))
        else:
            loss = compute_loss(train_model, batch, energy_weight, force_weight, device,
                                qw=charge_weight)
        loss.backward()

    best_f, best_f_patience, best_state, patience_counter = float("inf"), float("inf"), None, 0
    best_charge_mae, best_charge_state = None, None
    history = []
    t0 = time.time()
    start_ep = 0
    fingerprint = {"epochs": epochs, "lr": lr, "energy_weight": energy_weight, "force_weight": force_weight,
                   "charge_weight": charge_weight, "patience": patience, "log_every": log_every,
                   "min_delta": min_delta, "seed": seed, "loss_balance": loss_balance,
                   "n_train_batches": len(train_loader), "n_val_batches": len(val_loader)}
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if ck.get("fingerprint") == fingerprint:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            if uw is not None:
                uw.load_state_dict(ck["uw"])
            best_f, best_f_patience, best_state = ck["best_f"], ck["best_f_patience"], ck["best_state"]
            patience_counter, best_charge_mae = ck["patience_counter"], ck["best_charge_mae"]
            best_charge_state, history, start_ep = ck["best_charge_state"], ck["history"], ck["epoch"]
            t0 -= ck.get("elapsed_s", 0.0)
            torch.set_rng_state(ck["rng_torch"].cpu())
            if ck.get("rng_cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([x.cpu() for x in ck["rng_cuda"]])
            np.random.set_state(ck["rng_numpy"])
            print(f"  resumed from {checkpoint_path} at epoch {start_ep}", flush=True)
        else:
            stale = checkpoint_path + ".stale"
            os.replace(checkpoint_path, stale)
            print(f"  checkpoint config mismatch, moved to {stale}; starting fresh", flush=True)

    def _save_ckpt(ep_done):
        tmp = checkpoint_path + ".tmp"
        torch.save({"fingerprint": fingerprint, "epoch": ep_done, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "uw": uw.state_dict() if uw is not None else None,
                    "best_f": best_f, "best_f_patience": best_f_patience, "best_state": best_state,
                    "patience_counter": patience_counter, "best_charge_mae": best_charge_mae,
                    "best_charge_state": best_charge_state, "history": history, "elapsed_s": time.time() - t0,
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "rng_numpy": np.random.get_state()}, tmp)
        os.replace(tmp, checkpoint_path)

    stop_test = int(os.environ.get("CHARGEDISTILL_TEST_STOP_EPOCH", "0"))   # A/B only: exit after this epoch's checkpoint
    for ep in range(start_ep, epochs):
        model.train()
        for batch in train_loader:
            if not compile_probed:
                # torch.compile is lazy: wrapping never raises, failures (e.g.
                # unsupported double backward from create_graph=True during
                # training) only surface on first actual forward/backward.
                # Probe once, then fall back to eager for the rest of training.
                try:
                    _step(batch)
                except Exception as e:
                    print(f"  torch.compile failed at runtime ({e!r}); "
                          f"falling back to eager mode", flush=True)
                    train_model = model
                    _step(batch)
                compile_probed = True
            else:
                _step(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        sched.step()
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            m = evaluate(model, val_loader, device)
            f_mae = m["force_mae_meV_A"]
            tag = ""
            if f_mae < best_f:
                best_f, best_state = f_mae, copy.deepcopy(model.state_dict())
            if "charge_mae_me" in m:
                q_mae = m["charge_mae_me"]
                if best_charge_mae is None or q_mae < best_charge_mae:
                    best_charge_mae = q_mae
                    best_charge_state = copy.deepcopy(model.state_dict())
            if f_mae < best_f_patience - min_delta:
                best_f_patience, patience_counter, tag = f_mae, 0, " *"
            else:
                patience_counter += log_every
            qstr = f" q={m.get('charge_mae_me', float('nan')):.1f}me" if "charge_mae_me" in m else ""
            history.append({"epoch": ep + 1, **{k: v for k, v in m.items()
                                                if isinstance(v, float)}})
            print(f"  Ep {ep+1:4d}/{epochs}: E={m['energy_mae_meV_atom']:.2f} "
                  f"F={f_mae:.2f}{qstr} p={patience_counter}{tag}", flush=True)
            if patience_counter >= patience:
                print(f"  Early stop at epoch {ep+1}", flush=True)
                break
        if checkpoint_path is not None and (ep + 1) % checkpoint_every == 0:
            _save_ckpt(ep + 1)
            if stop_test and ep + 1 == stop_test:
                raise SystemExit(f"CHARGEDISTILL_TEST_STOP_EPOCH {stop_test}: stopped after the checkpoint")
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    if save_best_charge_path is not None and best_charge_state is not None:
        torch.save({"model_state_dict": best_charge_state}, save_best_charge_path)
    result = {"best_force_mae": best_f, "best_charge_mae": best_charge_mae,
              "history": history, "training_time_s": time.time() - t0}
    if uw is not None:
        result["uw_state_dict"] = uw.state_dict()
    return result
