# Licence policy: MIT code, upstream-inherited weights, published weights

Rule (Kiji, 2026-12-26, revised same day): Mimic is an open-source
research project with **non-commercial intent**. Stop optimising for
MIT-clean weights: **weights inherit their upstream data/base
licences**, labelled per file in `weights/`. Code and documentation
stay **MIT** (relicensed 2026-12-26; earlier Apache 2.0 versions keep
their irrevocable grant — see `LICENSE`). Every training run
publishes its weights + model card in `weights/` in the same commit
as its results; the only gate is a redistribution check against the
upstream terms.

Commercial-use note, stated plainly so nobody is misled: the MIT
code licence itself permits commercial use by others. This project's
non-commercial intent does not override that. What is restricted is
specific upstream-derived weights whose data terms are NC / SA /
research-only — check each model card. There is no project-wide
"non-commercial" licence.

This is an engineering policy, not legal advice. Items whose licence
text has not been read on an official record are marked
**unverified**.

## Tiers (provenance labels, no longer a training ban)

- **Tier A — permissive with attribution** (CC BY, CC0, MIT, Apache,
  BSD, ISC class): weights trained on Tier A data may be shared
  under permissive terms with attribution in `NOTICE` /
  `THIRD_PARTY_NOTICES.md`. Apache-2.0 components stay Apache-2.0
  inside an MIT project and are not re-labelled MIT.
- **Tier B — restricted upstream** (NC, SA, research-only, custom
  terms): **may train** (the earlier test-only hard gate is
  cancelled), but the resulting weights inherit the upstream terms:
  - NC/SA data (RAVDESS, CaFE — CC BY-NC-SA): derived weights may
    be shared non-commercially under the same licence, with
    attribution; model card states CC BY-NC-SA.
  - CREMA-D (ODbL/DbCL): shared with attribution; treat downstream
    use as ODbL-encumbered (share-alike reading below).
  - Research-only / no-redistribution terms (OGVC, MEAD, ESD,
    SAVEE — per-item check in the table): if the terms do not
    permit redistributing derived weights, the weight is **not
    published**; only aggregate metrics + a model card marked
    withheld with the reason.
  - emotion2vec weights (FunASR custom licence): redistribution of
    derivatives/finetunes only as that licence permits (attribution,
    keep model name); verify before publishing any such weight.
  Raw data and derived fixtures (clips, landmark/feature sequences)
  never enter this repo regardless of tier; only weights + model
  cards are published.
- **Unverified**: not downloaded, not used until the licence text is
  read on an official record.

## Weights publication rule

- Every training run: weights + `MODEL_CARD.md` (training data +
  licence, inherited terms, metrics with data layer + CI, file size
  + SHA-256, reproduction script) land in `weights/<name>/` in the
  same commit as the results; `weights/README.md` index updated.
- Single file >50 MB: Git LFS, or card-only with retrieval
  instructions, stated in the card.
- Redistribution check is the only gate: if upstream terms forbid
  sharing the derived weight, publish the card marked withheld +
  reason, metrics still reported.
- Upstream base models (GNM GLR, MediaPipe) are fetched from
  official sources, not redistributed here.

## Data audit

| Corpus | Licence | Tier | Training / weight sharing | Attribution / evidence |
|---|---|---|---|---|
| Emozionalmente (IT audio, 6,902/431) | CC BY 4.0 | A | train; share weights with attribution | Catania et al., DOI 10.5281/zenodo.12616095 |
| EmoDB (DE audio, ~535/10) | CC BY 4.0 (Zenodo record governs over audb CC0 listing) | A | train; share weights with attribution | Zenodo 7447302 |
| CREMA-D (EN AV, 7,442/91) | ODbL 1.0 + DbCL 1.0 | B | train; share weights with attribution, ODbL-encumbered downstream | Cao et al. 2014; github.com/CheyneyComputerScience/CREMA-D |
| RAVDESS (EN AV) | CC BY-NC-SA 4.0 | B | train; share derived weights non-commercially, same licence | zenodo.org/record/1188976 |
| CaFE (FR audio, 936/12) | CC BY-NC-SA 4.0 | B | train; share derived weights NC-SA | Zenodo 1478765 (v1.1) |
| OGVC (JA audio) | research-only, NII SRC, non-commercial, primarily university/public-institution | B | eligibility undecided; if obtained, derived-weight redistribution **unverified** — withheld until terms read | research.nii.ac.jp/src/en/OGVC.html |
| MEAD (AV, 60 actors) | Terms: NC research, no redistribution (Terms PDF **unverified**) | B | if access approved: train locally; weights withheld (no-redistribution reading) until Terms verified | results/sample-expansion/t1-corpus-survey.md |
| SAVEE (EN AV, 4 actors) | own research licence + registration (**unverified**) | B | sanity test; weights withheld until licence read | survey |
| ESD (ZH+EN audio) | research-purpose only, signed licence form | B | if obtained: local use; weights withheld unless form permits redistribution | HLTSingapore/Emotional-Speech-Data README |
| TESS (EN audio, 2 actors) | CC BY-NC vs NC-ND conflicting, **unverified** | B | excluded (2 actors, licence conflict) | survey |
| JTES (JA audio, 100 speakers) | distributor/terms **unverified** | unusable | — | survey |
| BAUM-1 (AV, 1,184/31) | UCI says CC BY 4.0, video by email; coverage of video **unverified** | A* candidate | nothing until written confirmation | archive.ics.uci.edu/dataset/473 |
| eNTERFACE'05 (AV, ~1,166–1,290/42) | "MIT-like" secondary claims; text **unverified** | A* candidate | nothing until licence text obtained | pul.uclouvain.be |
| T2 self-collected (planned) | project-owned under consent | A if consent covers sharing | train; share per consent terms | docs/t2-live-collection-protocol.md |

Excluded after audit (rights chain broken): Aff-Wild/2, VoxCeleb/
EmoVoxCeleb, CMU-MOSEI, MELD, SAMSEMO, EmotionTalk, IEMOCAP /
MSP-IMPROV (agreement-only), CHEAVD, BIRAFFE2 (no face video /
6-class labels).

## Fine-tuning / distillation provenance (fact, kept for labelling)

Fine-tuning a Tier B-trained model on Tier A data, or distilling a
Tier B teacher, keeps the Tier B derivation: such weights are
labelled with the Tier B upstream terms in their model card. This
no longer blocks anything — it only determines the label. Weights
whose whole path is Tier A are labelled permissive/CC BY as
applicable.

## CREMA-D note (ODbL + DbCL)

Aggregate metrics are closest to a Produced Work (attribution
only). Derived feature/fixture datasets are closest to a Derivative
Database (share-alike) and stay out of the repo. Trained weights
are grey in ODbL (no ML guidance); under the inherit-upstream rule
they are published with attribution and labelled ODbL-encumbered
downstream, not MIT. Current published CREMA-D weights:
`weights/phase2-models-v2/`, `weights/emotion-classifier-blendshape/`,
`weights/gnm-emotion-classifier/`.

## Code / model / dependency audit

| Component | Licence | Notes |
|---|---|---|
| GNM code + weights (google/GNM, google/gnm-v4) | Apache-2.0 | fetched upstream, not redistributed here |
| MediaPipe code + face_landmarker.task | Apache-2.0 | fetched at build, SHA-pinned |
| LiteRT / CameraX / AndroidX / Compose | Apache-2.0 (camera-core incl. libyuv BSD-3) | keep Apache notices |
| Kotlin | Apache-2.0 (**unverified** at official-text level) | JetBrains |
| emotion2vec code | claimed MIT, **unverified** | ddlBoJack/emotion2vec |
| emotion2vec weights | FunASR Model License v1.1 (custom; covers derivatives/finetunes, attribution + keep model name) | verify redistribution terms before publishing any derived weight; never trained/shipped so far |
| LightGBM / XGBoost | MIT / Apache-2.0 (secondary, **unverified**) | harness tools |
| scikit-learn / librosa | BSD-3 / ISC | harness tools |
| JUnit 4.13.2 | EPL-1.0 | test-only, not in shipped binary |

## History

2026-12-26 morning rule (Tier B test-only, MIT-clean shipped
weights, Tier A retrain) was superseded the same day by the
inherit-upstream + publish-weights rule above (Kiji: open-source
project, no commercial plan, share every training's weights in the
repo). The Tier A audio retrain measurement
(`results/tier-a-audio-retrain/`, licence cost -7.9pt) stands as
research data. Contributor audit for the MIT relicence: git authors
Kiji + Torque only, no external contributors.
