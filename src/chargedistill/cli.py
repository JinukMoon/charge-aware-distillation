"""Command-line interface: chargedistill <sample|label|cache|train|eval>.

The pipeline is config-driven. Labelling needs the teacher dependencies
(``matgl``); training/eval need only torch + ase. Run each stage in an
environment that has its dependencies.
"""
from __future__ import annotations

import argparse
import json

from .config import Config


def _add_config(p):
    p.add_argument("--config", required=True, help="path to a system .yaml config")


def cmd_sample(args):
    from .data import sample_dataset
    cfg = Config.from_yaml(args.config)
    sample_dataset(cfg.structure, args.out, n_rattle=cfg.n_rattle)


def cmd_label(args):
    from ase.io import read
    from .teachers import QETTeacher
    cfg = Config.from_yaml(args.config)
    frames = read(args.inp, index=":")
    QETTeacher(model_name=cfg.teacher).label_trajectory(frames, out_xyz=args.out)


def cmd_cache(args):
    from .data import build_cache
    cfg = Config.from_yaml(args.config)
    build_cache(args.inp, args.out, r_max=cfg.model.r_max)


def _build_model(cfg):
    from .models import NNMTP
    m = cfg.model
    return NNMTP(species_list=m.species_list, n_radial_basis=m.n_radial_basis,
                 n_radial_funcs=m.n_radial_funcs, r_max=m.r_max, hidden_dims=m.hidden_dims,
                 embed_dim=m.embed_dim, activation=m.activation, zbl=m.zbl, nu_max=m.nu_max,
                 zbl_r_inner=m.zbl_r_inner, zbl_r_outer=m.zbl_r_outer,
                 charge=m.charge, charge_mode=m.charge_mode, energy_qeq=m.energy_qeq)


def cmd_train(args):
    import torch
    from .data import get_dataloaders
    from .train import train_student
    cfg = Config.from_yaml(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # seed BEFORE model construction so the weight init is reproducible
    # (train_student re-seeds with the same value for the training loop)
    torch.manual_seed(cfg.train.seed)
    tl, vl = get_dataloaders(args.cache, val_split=cfg.train.val_split,
                             batch_size=cfg.train.batch_size, seed=cfg.train.seed)
    model = _build_model(cfg)
    res = train_student(model, tl, vl, device, epochs=cfg.train.epochs, lr=cfg.train.lr,
                        energy_weight=cfg.train.energy_weight, force_weight=cfg.train.force_weight,
                        charge_weight=cfg.train.charge_weight if cfg.model.charge else 0.0,
                        patience=cfg.train.patience, seed=cfg.train.seed)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg.__dict__,
                "result": {k: v for k, v in res.items() if k != "history"}}, args.out)
    print(f"saved model -> {args.out} (best F MAE {res['best_force_mae']:.2f} meV/A)", flush=True)


def cmd_eval(args):
    import torch
    from .data import get_dataloaders
    from .eval import evaluate
    cfg = Config.from_yaml(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, vl = get_dataloaders(args.cache, val_split=cfg.train.val_split,
                            batch_size=cfg.train.batch_size, seed=cfg.train.seed)
    model = _build_model(cfg)
    model.load_state_dict(torch.load(args.model, map_location=device)["model_state_dict"])
    model.to(device)
    m = evaluate(model, vl, device)
    summary = {k: v for k, v in m.items() if isinstance(v, float)}
    print(json.dumps(summary, indent=2))


def cmd_export(args):
    import dataclasses
    import torch
    from .export.lammps import export_v2
    cfg = Config.from_yaml(args.config)
    model = _build_model(cfg)
    model.load_state_dict(torch.load(args.model, map_location="cpu")["model_state_dict"])
    model.eval()
    export_v2(model, dataclasses.asdict(cfg.model), args.out)
    print(f"wrote LAMMPS model -> {args.out} (pair_style nnmtp2)", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="chargedistill",
                                description="Charge-aware distillation of foundation MLIPs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="generate geometry-only configs from a structure")
    _add_config(s); s.add_argument("--out", required=True); s.set_defaults(func=cmd_sample)

    s = sub.add_parser("label", help="label geometries with the QET teacher (E/F/charge)")
    _add_config(s); s.add_argument("--in", dest="inp", required=True)
    s.add_argument("--out", required=True); s.set_defaults(func=cmd_label)

    s = sub.add_parser("cache", help="build a neighbour-list cache from labelled frames")
    _add_config(s); s.add_argument("--in", dest="inp", required=True)
    s.add_argument("--out", required=True); s.set_defaults(func=cmd_cache)

    s = sub.add_parser("train", help="train the two-head student")
    _add_config(s); s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True); s.set_defaults(func=cmd_train)

    s = sub.add_parser("eval", help="evaluate parity (energy/force/charge MAE)")
    _add_config(s); s.add_argument("--cache", required=True)
    s.add_argument("--model", required=True); s.set_defaults(func=cmd_eval)

    s = sub.add_parser("export", help="write the trained student as a LAMMPS pair_style nnmtp2 binary")
    _add_config(s); s.add_argument("--model", required=True)
    s.add_argument("--out", required=True); s.set_defaults(func=cmd_export)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
