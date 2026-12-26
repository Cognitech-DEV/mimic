# Licence policy: MIT output, Tier A / Tier B inputs

Rule (Kiji, 2026-12-26): anything with a licence issue is either
**test data only**, or permissively licensed and used **with
attribution**. Mimic's own research output ships under **MIT**
(relicensed 2026-12-26; earlier versions were Apache 2.0 and that
grant is irrevocable for those versions — see `LICENSE`).

This is an engineering policy, not legal advice. Items whose licence
text has not been read on an official record are marked
**unverified** and are treated as unusable until verified.

## Tiers

- **Tier A — permissive with attribution** (CC BY, CC0, MIT, Apache,
  BSD, ISC class): may train shipped weights, may ship in the app /
  repo, attribution recorded in `NOTICE` / `THIRD_PARTY_NOTICES.md`.
  Apache-2.0 components stay Apache-2.0 inside an MIT project: ship
  the Apache text, retain copyright/attribution notices, pass through
  upstream NOTICE content, mark modified files. They are not
  re-labelled MIT.
- **Tier B — test-only** (NC, SA, research-only, custom restrictive
  terms): certification / test / research reference only. Never
  trains shipped weights (including fine-tuning or distilling from
  Tier B-trained weights/encoders), derived data never enters this
  repo, aggregate metrics may be reported with attribution.
- **Unverified**: not downloaded, not used, not a candidate until the
  licence text is read on an official record.

A shipped artifact's full training path (data + pretrained encoder +
feature extractor) must be Tier A end-to-end for the MIT claim.

## Data audit

| Corpus | Licence | Tier | Allowed use | Attribution / evidence |
|---|---|---|---|---|
| Emozionalmente (IT audio, 6,902/431) | CC BY 4.0 | A | train shipped, certify, aggregates | Catania et al., DOI 10.5281/zenodo.12616095; https://www.openslr.org/161/ |
| EmoDB (DE audio, ~535/10) | CC BY 4.0 (Zenodo record; audb's CC0 listing conflicts — Zenodo governs, do not skip attribution) | A | train shipped, certify, aggregates | Zenodo 7447302 |
| CREMA-D (EN AV, 7,442/91) | ODbL 1.0 (database) + DbCL 1.0 (contents) | B for shipped weights (see adjudication) | dev/test/regression, aggregate metrics with attribution | Cao et al. 2014; https://github.com/CheyneyComputerScience/CREMA-D |
| RAVDESS (EN AV) | CC BY-NC-SA 4.0 | B | local research/test, aggregates only | https://zenodo.org/record/1188976 |
| CaFE (FR audio, 936/12) | CC BY-NC-SA 4.0 | B | local test/certification probe, aggregates only | Zenodo 1219621 (v1.0 obsolete) / 1478765 (v1.1) |
| OGVC (JA audio) | research-only, NII SRC, non-commercial, primarily university/public-institution | B (eligibility undecided) | local test if obtained, aggregates only | http://research.nii.ac.jp/src/en/OGVC.html |
| MEAD (AV, 60 actors) | Terms of Use: NC research, no redistribution (Terms PDF itself **unverified**) | B | local test if access approved, aggregates only | survey: results/sample-expansion/t1-corpus-survey.md |
| SAVEE (EN AV, 4 actors) | own research licence + registration (**unverified** this round) | B | local sanity test, aggregates only | survey |
| ESD (ZH+EN audio) | research-purpose only, signed licence form by email | B | local test if obtained; never shipped training | https://raw.githubusercontent.com/HLTSingapore/Emotional-Speech-Data/master/README.md |
| TESS (EN audio, 2 actors) | CC BY-NC vs CC BY-NC-ND conflicting, **unverified** | B either way; excluded (2 actors) | — | survey |
| JTES (JA audio, 100 speakers) | proprietary / not publicly available, distributor **unverified** | unusable until terms confirmed in writing | — | survey |
| BAUM-1 (AV, 1,184/31) | UCI page says CC BY 4.0, but UCI hosts only the readme; video obtained by emailing authors — whether CC BY covers the video itself **unverified** | A* candidate | nothing until written confirmation that CC BY covers video + commercial training | https://archive.ics.uci.edu/dataset/473/baum+1. |
| eNTERFACE'05 (AV, ~1,166–1,290/42) | "MIT-like" per workshop, MIT per secondary papers; licence text **unverified** | A* candidate | nothing until licence text / author confirmation obtained | https://pul.uclouvain.be/book/?GCOI=29303100467490 |
| T2 self-collected (planned) | project-owned under consent | A if consent grants MIT-output training use | train shipped + certify (split by person) | docs/t2-live-collection-protocol.md |

Excluded after audit (rights chain broken or NC/SA): Aff-Wild/2
(non-commercial EULA, YouTube source), VoxCeleb/EmoVoxCeleb (dataset
CC BY but video copyright stays with owners; pseudo-labels),
CMU-MOSEI (annotation/video rights split, licence conflicting),
MELD (TV footage), SAMSEMO (annotations NC-SA), EmotionTalk (NC-SA),
IEMOCAP / MSP-IMPROV (agreement-only), CHEAVD (film/TV footage),
BIRAFFE2 (CC BY 4.0 but no face video / no 6-class labels — unusable
for the face branch).

**Face-branch gap:** no confirmed Tier A AV corpus exists today.
Audio Tier A is covered (Emozionalmente + EmoDB). Face shipped
training therefore waits on BAUM-1 / eNTERFACE'05 written
confirmation, or T2 self-collection. Until then the face branch can
be developed and tested on Tier B data, but a shipped face weight
trained on it cannot carry the MIT claim.

## Fine-tuning and distillation do not launder Tier B weights

Asked explicitly (Kiji, 2026-12-26): can a model trained on Tier B
data be fine-tuned at the end on MIT-clean (Tier A) data to make the
output MIT? **No.** Fine-tuning starts from weights that already
encode Tier B-derived information; the result remains a derivative
of the Tier B training, however much Tier A data is applied after.
The same holds for distillation: a student trained to imitate a
Tier B-trained teacher (its logits, embeddings, or pseudo-labels on
Tier A inputs) inherits the Tier B derivation and is not clean.
Policy: neither is used for shipped weights.

The clean route is shipped weights trained **from scratch, or from
Tier A-only initialization** (e.g. Apache-2.0 GNM/MediaPipe
encoders), on Tier A data only, end-to-end (data + pretrained
encoder + feature extractor). Tier B data remains test /
certification / research reference. One grey zone is stated plainly:
architecture and hyperparameter choices informed by Tier B
experiments are a weak derivative (knowledge, not weights). This
project treats that as acceptable research practice — the same
reading under which reading a paper's ablation table is not a
licence event — but it is marked here rather than hidden, and any
choice that can be re-derived on Tier A data should be.

## Face branch: MIT-clean options while no Tier A AV corpus exists

Until BAUM-1 / eNTERFACE'05 are confirmed in writing or T2
self-collection lands, the shipped face branch cannot be a
Tier B-trained classifier under the MIT claim. Options, with
accuracy cost stated only where measured:

1. **Hand-written rules / blendshape mapping** (project-owned
   coefficients, no training data): MIT-clean by construction.
   Cost: the original rule baseline measured 39.2% on RAVDESS
   actors 01+02 (120 clips, Tier B test) vs 51.5% face-only
   calibrated logreg LOAO (8 actors) — different samples, so the
   gap is indicative, not a controlled delta. Live behaviour of a
   modernized rule set is unmeasured.
2. **Per-user enrollment calibration only** (neutral-baseline
   parameters estimated on-device from the user's own face; no
   shipped learned face weights, or shipped weights only from
   option 1): MIT-clean, parameters are the user's data and never
   leave the device. Cost: enrollment alone without a learned
   classifier is unmeasured as a standalone face estimator; the
   enrolled-vs-population deltas measured so far (e.g. fused
   74.2% vs 62.6% whole-clip, CREMA-D consumed eval) assume a
   learned classifier underneath and do not transfer as a number.
3. **Audio-led shipped configuration** (Tier A audio model carries
   the estimate; face contributes L1/L2 signals and rules only):
   accuracy cost is whatever the Tier A audio retrain measures
   (results/tier-a-audio-retrain/), not pre-estimated here.
4. **Wait for Tier A face data** (BAUM-1/eNTERFACE'05 written
   confirmation, or T2): then train the face classifier from
   scratch on Tier A, same protocol as audio. Cost: time, unknown
   until data exists; no accuracy number is claimed in advance.

## CREMA-D adjudication (ODbL + DbCL)

Structure: database under ODbL 1.0, individual contents (clips)
under DbCL 1.0. DbCL is very permissive for contents (including
commercial use and sublicensing) but §2.2 requires also complying
with ODbL. ODbL share-alike (§4.4) applies to publicly used
*Derivative Databases*; §4.5(b) states producing a *Produced Work*
from the database does not create a Derivative Database, and §4.3
requires only attribution notice for Produced Works. §4.6: if a
Produced Work derives from a Derivative Database, that database (or
the changes/method) must be provided on request.
Sources: https://opendatacommons.org/licenses/dbcl/1-0/ ,
https://interoperable-europe.ec.europa.eu/licence/odc-open-database-license-odbl ,
https://osmfoundation.org/wiki/Licence_and_Legal_FAQ

Applied here, in increasing risk order:

1. **Aggregate metrics / paper numbers** — closest to a Produced
   Work: attribution suffices, share-alike not triggered. Low risk.
2. **Trained model weights** (`phase2_models.bin` and the JSON
   classifiers, currently CREMA-D-trained and shipped) — **grey**.
   ODbL (2010) does not address ML weights and no official FAQ
   answers this. Reading (a): weights are a Produced Work → 
   attribution only, MIT-distributable. Reading (b): weights encode
   the contents' statistical structure and the training intermediates
   (feature tables) are a Derivative Database → §4.4/§4.6 could
   require offering that database/method and encumber the weights.
   Non-invertibility supports (a); no precedent or official guidance
   backs it. **Unverified.**
3. **Derived feature/fixture datasets** (landmark/blendshape
   sequences) — closest to a Derivative Database: public
   distribution would trigger ODbL share-alike. Current practice
   (never committed) stands.

**Conservative ruling:** CREMA-D is **Tier B for shipped weights**
under the strict MIT-output rule. The currently shipped
CREMA-D-trained weights must not be claimed as clean MIT. Before an
MIT release, either (i) obtain written confirmation from the
CREMA-D rights holders that trained weights may be distributed
permissively, or (ii) retrain shipped weights on Tier A data only
(audio: Emozionalmente + EmoDB now; face: BAUM-1/eNTERFACE'05 if
confirmed, else T2), demoting CREMA-D to test/dev. Accuracy cost of
(ii) is unmeasured — audio-only Tier A training has no face branch,
so a fused shipped model cannot be Tier A-clean until the face gap
closes; expect the shipped configuration to be audio-led or
enrollment-calibrated in the interim, with the fused accuracy delta
to be measured, not assumed. Dev/test/regression use of CREMA-D and
attributed aggregate reporting continue unchanged.

## Code / model / dependency audit

| Component | Licence | Tier | Notes / evidence |
|---|---|---|---|
| GNM code (google/GNM) | Apache-2.0 | A | https://github.com/google/GNM/blob/main/LICENSE |
| GNM weights (google/gnm-v4) | Apache-2.0, commercial use stated | A | https://huggingface.co/google/gnm-v4 |
| MediaPipe code | Apache-2.0 | A | https://github.com/google-ai-edge/mediapipe |
| face_landmarker.task | Apache-2.0 (sub-model cards); intended-use notes (not identification/surveillance) recorded, not a licence restriction | A | Model Card MediaPipe Face Mesh V2 (storage.googleapis.com/mediapipe-assets) |
| LiteRT / TFLite | Apache-2.0 | A | https://github.com/google-ai-edge/LiteRT |
| CameraX / AndroidX / Compose | Apache-2.0 (camera-core includes libyuv BSD-3 parts) | A | AOSP; libyuv attribution to be added in notices |
| Kotlin | Apache-2.0 (**unverified** at official-text level this round) | A (provisional) | JetBrains |
| emotion2vec code | claimed MIT by secondary sources, no LICENSE verified (**unverified**) | undecided | https://github.com/ddlBoJack/emotion2vec |
| emotion2vec / emotion2vec+ weights | FunASR Model Open Source License Agreement v1.1 (custom; covers weights and derivatives incl. finetuned models; attribution + keep model name; denigration-forfeiture and licensor-revision clauses) | B (conservative) | https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE ; commercial-use clarification on record is for SenseVoice, applicability to emotion2vec **unverified**. Embedding-only + own head is grey. Research/test use; shipped use needs written confirmation |
| LightGBM | MIT (secondary evidence, **unverified** at official text) | A (provisional) | harness training tool |
| XGBoost | Apache-2.0 (secondary, **unverified**) | A (provisional) | harness training tool |
| scikit-learn | BSD-3-Clause | A | https://github.com/scikit-learn/scikit-learn/blob/main/COPYING |
| librosa | ISC | A | https://github.com/librosa/librosa |
| JUnit 4.13.2 | EPL-1.0 (weak copyleft) | test-only | testImplementation only, not in shipped binary; redistributing JUnit itself would require EPL terms for that module |

Harness-only tools (scikit-learn, LightGBM, XGBoost, librosa) do not
encumber output weights under the usual reading; they are registered
here regardless.

## Contributor / relicensing audit (2026-12-26)

`git log` authors: Kiji (Dr.MerdanBay) and Torque (the project
agent, Cognitech) only; no external contributors, no co-authored-by
trailers, DCO sign-offs present. No third-party copyright headers in
project source. Shipped binary assets in-repo are the CREMA-D-trained
classifier weights adjudicated above. Conclusion: project-owned code
and docs can be relicensed MIT cleanly; the only MIT-claim blocker is
the CREMA-D-trained shipped weights (and any future Tier B-trained
artifact), handled by the ruling above. Historical Apache 2.0
versions keep their grant.
