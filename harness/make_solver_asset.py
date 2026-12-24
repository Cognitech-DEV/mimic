"""Build the compact GNM solver asset for the app.

Extracts only what the GLR->expression solver needs from the full
53 MB gnm_head.npz: template + expression basis at the 729 GLR
landmark vertices, free dims only (350; tongue/iris/pupil locked).
Basis is per-dimension int16-quantized (values ~1e-4, fp16 would
lose them to subnormals). Layout (little-endian):

  magic "MGS1", int32 freeCount F, int32 landmarkCount N
  int16 freeIndices[F]
  float32 template[2N]            (x,y interleaved, y flipped)
  float32 basisScale[F]
  int16 basis[2N][F]              (row-major, dequantize * scale)

Size: 1458*350*2 ~= 1.02 MB. Generated at build time from the
official SHA-pinned downloads, never committed (model weights).

Usage: make_solver_asset.py <gnm_head.npz> <metadata.json> <out.bin>
"""
import json
import pathlib
import struct
import sys

import numpy as np


def main():
    npz_path, meta_path, out_path = sys.argv[1:4]
    z = np.load(npz_path)
    meta = json.load(open(meta_path))
    idx = np.array(meta["signatures"][0]["tasks"][0]["landmarks"]
                   ["landmark_indices"])
    names = [str(n) for n in z["expression_names"]]
    free = np.array([i for i, n in enumerate(names)
                     if not (n.startswith("tongue") or "iris" in n
                             or "pupil" in n)])
    template = z["template_vertex_positions"][idx][:, :2].astype(np.float64)
    template[:, 1] *= -1  # model y-up -> image y-down
    basis = z["expression_basis"][free][:, idx, :2].astype(np.float64)
    basis[:, :, 1] *= -1
    # A[row, dim], rows interleaved x,y per landmark.
    A = basis.transpose(1, 2, 0).reshape(-1, len(free))
    scale = np.abs(A).max(0) / 32767.0
    scale[scale == 0] = 1.0
    Aq = np.round(A / scale).astype(np.int16)
    err = np.abs(Aq.astype(np.float64) * scale - A).max()
    print(f"F={len(free)} N={len(idx)} quant max err={err:.3e}")

    out = pathlib.Path(out_path)
    with open(out, "wb") as f:
        f.write(b"MGS1")
        f.write(struct.pack("<ii", len(free), len(idx)))
        f.write(free.astype("<i2").tobytes())
        f.write(template.reshape(-1).astype("<f4").tobytes())
        f.write(scale.astype("<f4").tobytes())
        f.write(Aq.astype("<i2").tobytes())
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
