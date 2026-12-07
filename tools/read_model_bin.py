#!/usr/bin/env python3
"""Parse an NNMTP2 model.bin against docs/MODEL_BIN_FORMAT.md and print its header.

usage:  python tools/read_model_bin.py model.bin [model2.bin ...]
Exits non-zero if a file does not parse or leaves unread bytes.
"""
import struct
import sys


def parse(path):
    b = open(path, "rb").read()
    o = 0

    def i32():
        nonlocal o
        v = struct.unpack_from("<i", b, o)[0]
        o += 4
        return v

    def f64():
        nonlocal o
        v = struct.unpack_from("<d", b, o)[0]
        o += 8
        return v

    def vec():
        nonlocal o
        n = i32()
        o += 8 * n
        return n

    if b[:6] != b"NNMTP2":
        raise ValueError(f"{path}: bad magic {b[:6]!r}")
    o = 6
    h = {"n_species": i32()}
    h["species_Z"] = [i32() for _ in range(h["n_species"])]
    h["n_radial_basis"], h["n_radial_funcs"] = i32(), i32()
    h["r_min"], h["r_max"] = f64(), f64()
    h["descriptor_dim"], h["embed_dim"] = i32(), i32()
    if i32():
        h["zbl"] = (f64(), f64())
    nl = i32()
    h["energy_mlp_dims"] = [i32() for _ in range(nl + 1)]
    h["len_radial_coeffs"], h["len_species_embed"], h["len_energy_shift"] = vec(), vec(), vec()
    h["energy_param_lens"] = [vec() for _ in range(i32())]
    cm = h["charge_mode"] = i32()
    if cm == 1:
        h["local_param_lens"] = [vec() for _ in range(i32())]
    elif cm == 2:
        layout = h["qeq_head_layout"] = i32()
        if layout not in (2, 3):
            raise ValueError(f"{path}: unsupported qeq_head_layout {layout}")
        h["energy_qeq"] = bool(i32()) if layout == 3 else False
        h["eta_floor"] = f64()
        h["qeq_param_lens"] = [vec() for _ in range(i32())]
    elif cm != 0:
        raise ValueError(f"{path}: bad charge_mode {cm}")
    if o != len(b):
        raise ValueError(f"{path}: {len(b) - o} trailing bytes")
    return h


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        print(p, parse(p))


if __name__ == "__main__":
    main()
