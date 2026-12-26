# Published weights

Rule (Kiji, 2026-12-26): Mimic is an open-source, non-commercial-
intent research project. Code is MIT; **weights inherit their
upstream data/base licences** and are labelled per file — weights
are not claimed MIT unless their training path is permissive
(Tier A). Every training run publishes its weights + model card
here in the same commit as its results; the only gate is a
redistribution check against the upstream terms (see
`docs/license-policy.md`). Raw data and derived fixtures never
enter this repo. Files >50 MB go to Git LFS or card-only with
retrieval instructions.

Note on commercial use: the MIT code licence itself permits
commercial use by others. The restriction lives in specific
upstream-derived weights (NC/SA/research terms below), not in the
project as a whole; check each model card before use.

| Weight | Size | Upstream licence (inherited) | Headline metric | Status |
|---|---:|---|---|---|
| [phase2-models-v2](phase2-models-v2/MODEL_CARD.md) | 1,603,013 B | CREMA-D ODbL/DbCL (not MIT) | enrolled fused 75.1/73.4, consumed val | published |
| [emotion-classifier-blendshape](emotion-classifier-blendshape/MODEL_CARD.md) | 18,968 B | CREMA-D ODbL/DbCL (not MIT) | face 60.0, fresh actors 1021-1025 | published |
| [gnm-emotion-classifier](gnm-emotion-classifier/MODEL_CARD.md) | 20,286 B | CREMA-D ODbL/DbCL (not MIT) | no standalone archived metric | published |
| [phase2-pair2-both-new](phase2-pair2-both-new/MODEL_CARD.md) | — | CREMA-D ODbL/DbCL if exported | dev 83.6 / val* 80.6 (consumed) | not persisted; reproducible |
| [tier-a-audio](tier-a-audio/MODEL_CARD.md) | — | CC BY 4.0 x2 (attribution) | CV 54.2; CREMA-D eval 43.7 | not persisted; reproducible |

Inventory notes (2026-12-26): no other persisted trained weights
exist in the repo or on the dev hosts — earlier research configs
(RAVDESS LOAO, pair 3/4, cross-corpus) trained in memory and
archived metrics only; caches/probability dumps are derived data,
not weights, and stay local. emotion2vec was never trained on or
shipped; no weights exist. Upstream base models (GNM GLR,
MediaPipe face_landmarker) are fetched from their official
sources, not redistributed here.
