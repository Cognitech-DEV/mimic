# Asset pipeline

Offline conversion from upstream GNM assets to the compact runtime format
the app ships. Nothing produced here is committed to git; outputs are
versioned release assets with SHA-256 checksums recorded in
`GnmAssetManifest`.

Planned steps (ROADMAP v0.3.0):

1. Download `gnm_head.npz` from the official Hugging Face repository
   (https://huggingface.co/google/gnm-v4) at a pinned revision; verify
   SHA-256 and size (53,838,789 bytes at the revision checked 2026-12-22).
2. Evaluate the neutral mesh and the 68 OpenXR blendshape deltas from the
   383-dimension expression basis via the GNM OpenXR mapper.
3. Quantize deltas to fp16 (about 7.3 MB total) and pack with topology,
   UVs, and joint data into the runtime asset format.
4. Emit the asset manifest entry (name, URL, SHA-256, size) for the app.

`convert_gnm_assets.py` is the entry point; it currently documents the
interface and fails loudly until the conversion is implemented, so CI can
never silently ship a placeholder asset.
