"""Export a trained NN-MTP student to the binary files read by the C++ LAMMPS
pair styles.

``export_v2`` (used by ``chargedistill export``) writes the ``NNMTP2`` format read
by ``pair_style nnmtp2``: the energy/force model together with the charge head
(local readout or Qeq), so LAMMPS writes every atom's charge at every step. The
format is described in ``docs/MODEL_BIN_FORMAT.md``. ``export_v1`` writes the
older energy/force-only ``NNMTP1`` format and is kept for backward compatibility.
"""
from __future__ import annotations

import os
import struct


def export_v1(model, config, out_path):
    model.eval()
    n_species = len(config['species_list'])
    n_radial_basis = config['n_radial_basis']
    n_radial_funcs = config['n_radial_funcs']
    r_min = config.get('r_min', 0.0)
    r_max = config['r_max']
    embed_dim = config.get('embed_dim', 16)
    hidden_dims = config['hidden_dims']
    nu_max = config.get('nu_max', 2)
    n_mu = n_radial_funcs
    desc_dim = n_mu
    if nu_max >= 1:
        desc_dim += n_mu + n_mu * (n_mu - 1) // 2
    if nu_max >= 2:
        desc_dim += n_mu
    with open(out_path, 'wb') as f:
        f.write(b'NNMTP1')
        f.write(struct.pack('i', n_species))
        for z in config['species_list']:
            f.write(struct.pack('i', int(z)))
        f.write(struct.pack('i', n_radial_basis))
        f.write(struct.pack('i', n_radial_funcs))
        f.write(struct.pack('d', r_min))
        f.write(struct.pack('d', r_max))
        f.write(struct.pack('i', desc_dim))
        f.write(struct.pack('i', embed_dim))
        use_zbl = bool(getattr(model, "use_zbl", config.get("zbl", False)))
        f.write(struct.pack('i', 1 if use_zbl else 0))
        if use_zbl:
            f.write(struct.pack('d', float(model.zbl.r_inner)))
            f.write(struct.pack('d', float(model.zbl.r_outer)))
        n_mlp_layers = len(hidden_dims) + 1
        f.write(struct.pack('i', n_mlp_layers))
        all_dims = [desc_dim + embed_dim] + list(hidden_dims) + [1]
        for d in all_dims:
            f.write(struct.pack('i', d))

        def write_vec(data):
            flat = data.detach().cpu().numpy().flatten()
            f.write(struct.pack('i', len(flat)))
            for v in flat:
                f.write(struct.pack('d', float(v)))

        write_vec(model.descriptor.radial_coeffs)
        write_vec(model.species_embedding.weight)
        write_vec(model.energy_shift)
        mlp_params = list(model.mlp.parameters())
        f.write(struct.pack('i', len(mlp_params)))
        for p in mlp_params:
            write_vec(p)
    print(f"  Exported NNMTP1: {out_path} ({os.path.getsize(out_path)/1024:.1f} KB), "
          f"desc_dim={desc_dim}", flush=True)


def export_v2(model, config, out_path):
    """Export a trained NN-MTP student to the ``NNMTP2`` binary read by the
    C++ ``pair_nnmtp2`` LAMMPS pair style.

    Adds the two charge heads (local / qeq) on top of the v1 (NNMTP1)
    energy/force format. Charges are a forward-only readout unless the model
    sets ``energy_qeq=True`` (qeq mode only), in which case the Qeq site
    energy sum_i (chi_i q_i + 1/2 eta_i q_i^2) is part of the PES and the
    pair style reproduces it (and its envelope-theorem forces) as well.

    Format note: the qeq charge head is a single merged MLP
    (2 outputs: chi, raw_eta) rather than two separate chi/eta MLPs. The
    ``NNMTP2`` magic and overall layout are unchanged, but an int field
    ``qeq_head_layout`` is written right after ``charge_mode``:
    ``1`` = legacy split (chi_head + eta_head, two separate param blocks --
    no longer produced by this exporter, kept as a format value for old
    readers/converters), ``2`` = merged (one qeq_head param block with a final
    Linear(hidden, 2) layer), ``3`` = merged, followed by an extra int32
    ``energy_qeq`` (0/1) field before ``eta_floor``.

    Layout 3 is written ONLY when ``energy_qeq`` is on, so an energy_qeq=False
    model still produces byte-identical output to the pre-energy_qeq exporter,
    and old bins still load (as energy_qeq off) in the current C++ reader. The
    reverse pairing -- an energy_qeq bin read by a pre-energy_qeq loader --
    fails loudly with "Unsupported qeq_head_layout" rather than silently
    dropping the site energy.
    """
    model.eval()
    energy_qeq = bool(getattr(model, "energy_qeq", config.get("energy_qeq", False)))

    n_species = len(config['species_list'])
    n_radial_basis = config['n_radial_basis']
    n_radial_funcs = config['n_radial_funcs']
    r_min = config.get('r_min', 0.0)
    r_max = config['r_max']
    embed_dim = config.get('embed_dim', 16)
    hidden_dims = config['hidden_dims']
    nu_max = config.get('nu_max', 2)
    n_mu = n_radial_funcs
    desc_dim = n_mu
    if nu_max >= 1:
        desc_dim += n_mu + n_mu * (n_mu - 1) // 2
    if nu_max >= 2:
        desc_dim += n_mu

    use_charge = bool(getattr(model, "use_charge", config.get("charge", False)))
    charge_mode_str = getattr(model, "charge_mode", config.get("charge_mode", "local"))
    charge_mode = 0
    if use_charge:
        charge_mode = 1 if charge_mode_str == "local" else 2
    if energy_qeq and charge_mode != 2:
        raise ValueError(
            "export_v2: energy_qeq requires the qeq charge head "
            f"(charge={use_charge}, charge_mode={charge_mode_str!r})")

    with open(out_path, 'wb') as f:
        f.write(b'NNMTP2')
        f.write(struct.pack('i', n_species))
        for z in config['species_list']:
            f.write(struct.pack('i', int(z)))
        f.write(struct.pack('i', n_radial_basis))
        f.write(struct.pack('i', n_radial_funcs))
        f.write(struct.pack('d', r_min))
        f.write(struct.pack('d', r_max))
        f.write(struct.pack('i', desc_dim))
        f.write(struct.pack('i', embed_dim))
        use_zbl = bool(getattr(model, "use_zbl", config.get("zbl", False)))
        f.write(struct.pack('i', 1 if use_zbl else 0))
        if use_zbl:
            f.write(struct.pack('d', float(model.zbl.r_inner)))
            f.write(struct.pack('d', float(model.zbl.r_outer)))
        n_mlp_layers = len(hidden_dims) + 1
        f.write(struct.pack('i', n_mlp_layers))
        all_dims = [desc_dim + embed_dim] + list(hidden_dims) + [1]
        for d in all_dims:
            f.write(struct.pack('i', d))

        def write_vec(data):
            flat = data.detach().cpu().numpy().flatten()
            f.write(struct.pack('i', len(flat)))
            for v in flat:
                f.write(struct.pack('d', float(v)))

        write_vec(model.descriptor.radial_coeffs)
        write_vec(model.species_embedding.weight)
        write_vec(model.energy_shift)
        mlp_params = list(model.mlp.parameters())
        f.write(struct.pack('i', len(mlp_params)))
        for p in mlp_params:
            write_vec(p)

        f.write(struct.pack('i', charge_mode))
        if charge_mode == 1:
            local_params = list(model.charge_head.head.parameters())
            f.write(struct.pack('i', len(local_params)))
            for p in local_params:
                write_vec(p)
        elif charge_mode == 2:
            # qeq_head_layout: 1=legacy split chi/eta MLPs (not produced here),
            # 2=merged single MLP with 2 outputs (chi, raw_eta), 3=merged plus
            # an explicit energy_qeq int32 -- see export_v2 docstring. Layout 2
            # is kept for energy_qeq=False so those bins stay byte-identical to
            # the pre-energy_qeq format.
            f.write(struct.pack('i', 3 if energy_qeq else 2))
            if energy_qeq:
                f.write(struct.pack('i', 1))
            f.write(struct.pack('d', float(model.charge_head.eta_floor)))
            qeq_params = list(model.charge_head.qeq_head.parameters())
            # The C++ reader indexes out[0]=chi and out[1]=raw_eta
            # unconditionally, so a head with any other output width would be
            # read out of bounds or silently misinterpreted. The final
            # parameter is the last layer's bias, whose length is that width.
            final_bias = qeq_params[-1]
            if final_bias.dim() != 1 or final_bias.shape[0] != 2:
                raise ValueError(
                    "export_v2: the merged qeq head must end in Linear(hidden, 2) "
                    f"producing (chi, raw_eta); got final bias of shape "
                    f"{tuple(final_bias.shape)}")
            f.write(struct.pack('i', len(qeq_params)))
            for p in qeq_params:
                write_vec(p)

    print(f"  Exported NNMTP2: {out_path} ({os.path.getsize(out_path)/1024:.1f} KB), "
          f"desc_dim={desc_dim}, charge_mode={charge_mode}, energy_qeq={int(energy_qeq)}",
          flush=True)
