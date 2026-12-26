# pop-os resource ledger (Mimic)

Purpose: every Mimic footprint on pop-os (Kiji's GitHub CI/CD runner
first, dev machine second), so the machine can be restored to its
pre-Mimic state from this ledger alone. Record-only: nothing here is
deleted until Kiji says so. Update this file in the same commit as any
change that adds/removes pop-os footprint.

Host baseline (2026-12-24 12:00 JST): 14 cores, 30 GiB RAM,
disk 929G total / 90G used / 793G avail (11%). CI runners:
`/opt/actions-runner/runner-{1,2,3}` (user `ghrunner`, idle listeners;
never modify). Mimic work runs `nice -n 10` and defers to CI load.
No Mimic cron jobs, no Mimic systemd units, no listening ports owned
by Mimic. Transient processes only: Gradle/Kotlin daemons during
builds (see below), harness python during extraction runs.

Sizes are apparent bytes (`du -sb`-style) at 2026-12-24 12:01 JST
unless noted; `du -sh` block usage is slightly lower.

## 1. `~/mimic-build` — Android build tree, 2,172,667,777 B (2.1G), 13,695 files

| Path | Size | Contents |
|---|---|---|
| `mimic-repo/` | 606,595,815 B | repo checkout; `app/` 571M is build output (APKs, intermediates) |
| `sdk/` | 589,732,550 B | Android SDK (build-tools 298M, cmdline-tools 148M, platforms 142M, platform-tools 22M) |
| `jdk-17.0.21.1+2/` | 332,698,638 B | Temurin JDK 17 |
| `jdk.tar.gz` | 193,630,735 B | JDK archive (kept) |
| `cmdtools.zip` | 153,607,504 B | SDK cmdline-tools archive (kept) |
| `gradle-8.9/` | 151,055,340 B | Gradle 8.9 |
| `gradle.zip` | 136,114,148 B | Gradle archive (kept) |
| `mimic-src.tgz` | 9,219,749 B | source sync tarball (latest) |
| `build*.log`, `bundle.tgz` | ~16 KB | build logs |

Restore: stop daemons (below), then `rm -rf ~/mimic-build`.

## 2. `~/mimic-harness` — research harness + data, 9,478,593,872 B (9.1G), 43,619 files

| Path | Size | Contents |
|---|---|---|
| `data/` | 5,978,772,094 B | RAVDESS: 8 actor zips (~4.46G), `clips/` 1.4G (308 mp4 present; 480-clip extracts exist, some clips no longer on disk), `face_landmarker.task` 3.6M |
| `crema-d/` | 1,302,311,212 B | CREMA-D clone (24,281 files); see §4 for LFS state |
| `.venv/` | 1,481,920,277 B | Python 3.12.3 venv; packages in §3 (grew 2026-12-24, xgboost/lightgbm) |
| `cremad_glr_sequence/` | 267,429,623 B | GLR lm+var, CREMA-D actors 1001–1010, 807 clips |
| `glr_sequence/` | 204,559,224 B | GLR lm+var, RAVDESS, 480 clips |
| `cremad_v2_glr_sequence/` | 118,270,273 B | GLR lm+var, CREMA-D 1011–1015, 410 clips |
| `cremad_val_glr_sequence/` | 114,947,285 B | GLR lm+var, CREMA-D 1016–1020, 404 clips |
| `glr/` | 113,018,999 B | `gnm_head.npz` 52M, `model_fp32.tflite` 32M, `model_fp16.tflite` 17M, `model_int8.tflite` 8.5M, `metadata.json` |
| `glr_sequence_solved/` | 71,458,795 B | solver cold (383-dim), RAVDESS, 480 clips |
| `cremad_glr_solved/` | 46,973,237 B | solver cold, CREMA-D 1001–1010, 807 clips |
| `glr_solver_results/` | 39,429,562 B | solver experiment outputs, 11 files |
| `cremad_v2_glr_solved/` | 20,688,026 B | solver cold, CREMA-D 1011–1015, 410 clips |
| `cremad_val_glr_solved/` | 20,073,413 B | solver cold, CREMA-D 1016–1020, 404 clips |
| `fixtures/` | 13,725,498 B | blendshape/audio JSON caches + `timeseries.npz` 7.9M |
| `mp_cremad/` | 2,918,705 B | MediaPipe aggregates, CREMA-D 1011–1020, 814 clips |
| `mp_ravdess/` | 1,726,160 B | MediaPipe aggregates, RAVDESS, 480 clips |
| `egl-libs/` | 1,482,863 B | extracted EGL libs for MediaPipe (`LD_LIBRARY_PATH`) |
| `mp_cremad_shipped_val/` | 757,046 B | MediaPipe aggregates, shipped-weights eval, 410 clips |
| `hetero-sim-out/`, `system_eval_results/`, `glr_results/` | ~388 KB | experiment outputs |
| `*.py` (34 scripts), `*.log`, `*.done`, `*.png`, `*.json`, `*.txt`, `*.sh` | ~1.2 MB | harness code (mirrored in repo `harness/`), logs, plots, results |

Restore: `rm -rf ~/mimic-harness` (contains the only copies of
RAVDESS/CREMA-D data and all derived features on this machine;
re-download/re-extract to recreate).

## 3. Harness venv packages (`~/mimic-harness/.venv`, Python 3.12.3)

Direct: mediapipe 1.5.0, ai-edge-litert 2.5.0, opencv-contrib-python
5.1.0.95, opencv-python-headless 5.1.0.95, librosa 1.0.1,
scikit-learn 1.10.0, scipy 1.18.1, numpy 2.5.5, matplotlib 3.11.2,
flatbuffers 25.12.19, sounddevice 0.5.6, requests 2.34.2,
xgboost 3.5.0 + lightgbm 4.7.0 (added 2026-12-24 for phase-2
pair-1 model cells; +323,427,665 B venv growth incl. transitive
nvidia-nccl-cu13 2.32.7, 214,632,329 B under `nvidia/`; xgboost
96,069,171 B + xgboost.libs 2,114,857 B, lightgbm 10,215,393 B).
Transitive (pip list, 2026-12-24): absl-py 2.5.1, backports.strenum
1.2.8, certifi 2026.11.20, cffi 2.1.1, charset-normalizer 3.5.3,
cloudpickle 3.1.3, contourpy 1.4.0, cycler 0.12.1, decorator 5.3.2,
fonttools 4.69.1, idna 3.22, joblib 1.6.0, kiwisolver 1.5.1,
lazy-loader 0.6, llvmlite 0.50.0, ml_dtypes 0.7.0, msgpack 1.2.4,
narwhals 2.31.0, numba 0.68.1, packaging 26.4, pillow 13.0.0,
pip 26.3.1, platformdirs 4.16.0, pooch 1.9.0, protobuf 7.37.1,
pycparser 3.12, pyparsing 3.3.4, python-dateutil 4.0.0,
soundfile 0.14.0, soxr 1.2.0, threadpoolctl 3.8.0, tqdm 4.70.2,
typing_extensions 4.16.0, tzdata 2026.6, urllib3 2.8.1.
Nothing installed system-wide for Mimic (no apt/pip-global changes
recorded). Restore: covered by `rm -rf ~/mimic-harness`.

## 4. CREMA-D LFS state (2026-12-24, before phase-2 completion)

7,442 clips, 91 actors (1001–1091). Phase-2 split (frozen
2026-12-24): train pool actors 1001–1080 = 6,540 clips; validation
actors 1081–1091 = 902 clips (extraction only, zero tuning).

| Subdir | Real files | LFS pointers | Pointer-declared bytes |
|---|---|---|---|
| `VideoFlash/*.flv` | 2,031 (actors 1001–1025), 694.8 MB | 5,411 (1026–1091) | 1,748.3 MB |
| `AudioWAV/*.wav` | 1,621 (actors 1001–1020), 140.1 MB | 5,821 (1021–1091) | 465.8 MB |
| `AudioMP3/*.mp3` | 0 | 7,442 | 625.1 MB (not downloaded; unused) |

`crema-d/` also holds response CSVs (~65M), `processedResults/`
4.4M, docs/scripts. pop-os has no `git-lfs`; completion ran via
`harness/phase2_lfs_download.py` (media.githubusercontent.com,
size+sha256 verified per object).

**Completed 2026-12-24 12:26 JST**: 11,232 objects,
2,214,089,858 B downloaded in 1,444 s, 0 failures
(`~/mimic-harness/phase2_download.log`). Final state:
`VideoFlash` 7,442/7,442 real (2,443,021,141 B), `AudioWAV`
7,442/7,442 real (605,899,936 B), `AudioMP3` still 7,442 pointers
(968,558 B, intentionally not downloaded). `crema-d/` total
3,514,934,973 B.

## 5. Shared / pre-existing paths Mimic touches (do NOT blind-delete)

| Path | Size | Note |
|---|---|---|
| `~/.gradle/` | 1,285,746,053 B | predates mimic-build (2026-12-13); shared caches/daemons. Mimic builds add to it. Restore only with Kiji confirmation: stop daemons, `rm -rf ~/.gradle` |
| `~/.android/` | 6,338,476 B | from 2026-12-13, pre-existing |
| `~/.cache/pip/` | 349M | shared pip cache; harness installs contribute. `pip cache purge` if restoring |
| `~/.cache/matplotlib/` | 296K | harness plots |

Transient processes (not resident): Gradle daemon
(`~/mimic-build/gradle-8.9`, JDK above, ~3.3G RSS while alive) and
Kotlin compile daemon (~1.5G RSS), auto-expire after idle timeout;
stop explicitly with `~/mimic-build/gradle-8.9/bin/gradle --stop`
(and kill any remaining `KotlinCompileDaemon`). Harness extraction
workers exist only during a run (`phase2_extract.py`, 8 workers,
nice 10). No Mimic ports, cron, or systemd units.

## 6. Phase-2 extraction outputs (`~/mimic-harness/phase2/`)

Full CREMA-D extraction, protocol identical to `pair4_extract.py`
(every 2nd frame; GLR center-crop 448 fp16; BatchSolver iters=4;
MediaPipe blendshape mean/peak/std + pose/gaze; audio 33-dim).
Script: `harness/phase2_extract.py`. Actors 1001–1020 outputs from
phase 1 are hardlinked in (591,300,562 B shared, no extra disk);
the rest is new. Apparent size 2,578,579,049 B, of which new disk
1,980,915,038 B + `audio.json`/`meta.json`/`summary.json` ~6.4 MB.

| Path | Apparent size | Contents |
|---|---|---|
| `phase2/glr_sequence/` | 2,166,370,526 B | GLR lm+var, 7,442 clips (1,621 hardlinked) |
| `phase2/glr_solved/` | 379,154,324 B | solver cold 383-dim, 7,442 clips (1,621 hardlinked) |
| `phase2/mp/` | 26,690,750 B | MediaPipe aggregates, 7,442 clips (814 hardlinked) |
| `phase2/audio.json` | 5,582,183 B | audio features, 7,442 rows × 33 dims |
| `phase2/meta.json` | 780,509 B | clip/actor/emotion/split index |
| `phase2/summary.json` | 757 B | stage timings + coverage audit |
| `phase2_download.log`, `phase2_extract{,2,3}.log`, `phase2_extract.done` | ~30 KB | run logs (in `~/mimic-harness/`) |

Coverage audit (2026-12-24 14:04 JST, exit 0): train 6,540 +
validation 902 clips in **every** modality, 0 failures, all values
finite. Exceptions: 1 train clip with no MediaPipe face
(`1076_MTI_SAD_XX.flv`, saved `frames=0`); source anomalies
`1064_IEO_DIS_MD.flv` is 1,851 frames (925 extracted) and
`1076_MTI_NEU_XX.flv` is 2 frames (1 extracted). Solver reprojection
mean on newly solved clips: 7.07 px. Validation actors 1081–1091
were extracted only — no training/tuning touched them.

Stage wall times: GLR 4,767 s (8 workers), solver 34.7 s,
MediaPipe 460.5 s, audio 11.5 s. Two operational notes, both fixed
in-script: BLAS must be pinned to 1 thread/worker (unpinned solver
thrashed to load >80 and was killed/restarted from checkpoint);
pools must use spawn (fork deadlocked librosa/numba audio workers).

Restore: `rm -rf ~/mimic-harness/phase2 ~/mimic-harness/phase2_*.log
~/mimic-harness/phase2_extract.done` (hardlinked phase-1 originals
survive). Full restore remains §1+§2+§5.

Also observed 2026-12-24 14:05 JST (concurrent NNAPI/resize work,
not phase-2): `~/mimic-harness/_tmp_*.tflite`, 27 files,
900,686,736 B. Restore: `rm ~/mimic-harness/_tmp_*.tflite` once
that work lands. Disk after phase 2: 929G / 95G used / 788G avail.

## 7. T1 corpora (`~/mimic-harness/t1-corpora/`), 1,964,969,492 B, 8,408 files

Added 2026-12-26 (T1 acquisition rounds 1-2, Kiji-approved; detail
and licence reconciliation in
`results/sample-expansion/t1-download-ledger.md`). Raw corpora,
harness host only, never committed. Sizes apparent bytes at
2026-12-26 13:51 JST; disk after: 929G / 105G used / 777G avail.

| Path | Size | Contents |
|---|---|---|
| `emozionalmente/` | 1,290,759,667 B | CC BY 4.0 Tier A (Zenodo 12616095 v1.1): `emozionalmente.zip` 558,910,248 B (md5 `398c6502…`, sha256 `6a1fed88…d3d2b9`) + `extracted/` 731,846,262 B (6,902 WAV 16 kHz, metadata/split CSVs) + `LICENSE-emozionalmente.txt` + `consumption-log.md` (official test split hash-frozen, untouched) |
| `emodb/` | 87,706,954 B | CC BY 4.0 Tier A (Zenodo 7447302 v1.3.0, added round 2): `emodb.zip` 39,981,818 B (md5 `9d21362d…`, sha256 `1beeeee9…60155`) + `extracted/` 47,720,736 B (535 WAV 16 kHz, audformat CSV/PKL/YAML) + `LICENSE-emodb.txt` + `consumption-log.md` (shipped train/test split hash-frozen, test untouched). Archive db.yaml claims CC0-1.0; record CC BY 4.0 governs |
| `cafe-nc/` | 586,502,871 B | **CC BY-NC-SA 4.0 Tier B test-only, local-only** (Zenodo 1478765 v1.1, replaced v1.0 in round 2): `CaFE_48k.zip` 187,220,691 B (md5 `5153e809…`, sha256 `8502b249…529`) + `extracted/` 399,277,650 B (936 WAV 48 kHz + Version-ChangeLog.txt) + `LICENSE-cafe.txt` + `consumption-log.md` (template, split not frozen). 192 kHz parts not downloaded. v1.0 copy deleted 2026-12-26 after diff verification (actor 11/12 swap + one updated clip); re-fetchable from Zenodo 1219621, hashes in the download ledger |

Not present: OGVC/MEAD/JTES/ESD/SAVEE (application / unverified /
not this round). A staging copy also exists on the dev VM at
`~/workspace/mimic-harness/t1-staging/` (same three corpora, same
bytes; not pop-os footprint). Restore:
`rm -rf ~/mimic-harness/t1-corpora` (re-download from Zenodo to
recreate; CaFE NC terms apply to any copy). Full restore remains
§1+§2+§5 (t1-corpora is inside `~/mimic-harness`, so §2 restore
already covers it).

## 8. Change log

- 2026-12-24 12:01 JST: ledger created (phase 2 pair 1A), baseline
  §§1–5, pushed `abd7be2`.
- 2026-12-24 12:26 JST: CREMA-D LFS completion done (§4):
  +2,214,089,858 B download, `crema-d/` 1.30G → 3.51G apparent.
- 2026-12-24 14:04 JST: phase-2 full extraction done (§6):
  +~1.99G new disk. Nothing deleted.
- 2026-12-24 12:0x JST: debug-log export + NNAPI three-delegate
  build (`:app:lintDebug :app:testDebugUnitTest :app:assembleDebug`)
  in existing `~/mimic-build` tree; APK copied out to dev workspace.
  No new directories, downloads, ports, or services; build outputs
  under `~/mimic-build/mimic-repo/app/` covered by §1 restore.
- 2026-12-24 14:11 JST: phase-2 pair-1 academic training done
  (task C): pip-installed xgboost 3.5.0 + lightgbm 4.7.0 into
  harness venv (+323,427,665 B, §3); new files
  `~/mimic-harness/phase2_pair1_eval.py`, `phase2_pair1.log`,
  `phase2_pair1.done`, `phase2_pair1_results.{json,csv}`
  (~27 KB total). Disk 929G / 95G used / 787G avail. Nothing
  deleted; restore unchanged (`rm -rf ~/mimic-harness`).
- 2026-12-24 14:17 JST: phase-2 main config export + ship build:
  new file `~/mimic-harness/export_phase2_models.py` (~13 KB),
  outputs in /tmp (`phase2_models.bin` 801,885 B, fixture/report
  ~50 KB, transient, restore `rm /tmp/phase2_*`); build in existing
  `~/mimic-build` tree (`build-phase2-export.log`), APK copied out.
  No new directories/downloads/ports/services; restore unchanged.
- 2026-12-24 16:00 JST: phase-2 pair-2 academic done: new files
  `~/mimic-harness/phase2_pair2_extract.py` (5,618 B),
  `phase2_pair2_eval.py` (16,983 B), `phase2_pair2.log` (3,411 B),
  `phase2_pair2_results.{json,csv}` (24,311 B),
  `phase2_pair2_probs.npz` (7,480,965 B),
  `phase2/audio_rich.json` (24,299,190 B, 7,442x161),
  `phase2/face_dyn_cache.npz` (120,172,256 B). No installs, no
  downloads, nothing deleted; restore unchanged
  (`rm -rf ~/mimic-harness`).
- 2026-12-24 16:12 JST: live-bias fix (results/live-bias/): new
  harness files `live_bias_eval.py`, `live_bias_train.py`,
  `live_bias_face_seq.py`, `app_audio_features.py`,
  `make_live_bias_plot.py` (~50 KB) and caches
  `live_bias_audio_segment.npz` 2.0M, `live_bias_mp_seq_val.npz`
  14M, `live_bias_glr_squash_val.npz` 288M in `~/mimic-harness/`
  (restore: `rm ~/mimic-harness/live_bias_*`); export v2 outputs
  in /tmp (`phase2_models.bin` 1,603,013 B, fixture/report);
  build in existing `~/mimic-build` tree
  (`build-live-bias.log`, lint+test+assemble green), APK copied
  out. No new directories/downloads/ports/services.
- 2026-12-24 18:29 JST: debug-log lifecycle schema v2 build
  (`build-debuglog-lifecycle.log`, lint+test+assemble green,
  GIT_COMMIT=b3a28d610ae8 baked into BuildConfig; APK
  versionCode 1567289 / versionName 0.2.0+b3a28d610ae8,
  154,876,412 B, sha256 5f2beeb7…04ee6d) in existing
  `~/mimic-build` tree; source tarball refreshed
  (`mimic-src.tgz`); `/tmp/apkcheck` dex-strings scratch on pop-os
  (restore: `rm -rf /tmp/apkcheck`). No new directories/downloads/
  ports/services; restore unchanged.
- 2026-12-24 20:18 JST: GLR GPU delegate fix build
  (`build-gpu-delegate.log`, lint+test+assemble green,
  GIT_COMMIT=278f6106e713 baked into BuildConfig; APK
  154,876,416 B, sha256 64546377…b90d) in existing
  `~/mimic-build` tree; source tarball refreshed
  (`mimic-src.tgz`). No new directories/downloads/ports/services;
  restore unchanged.
- 2026-12-24 20:25 JST: debug-log collection-gate build
  (`build-collect-gate.log`, lint+test+assemble green; APK
  154,892,784 B, sha256 bc9eb22e…0133) in existing
  `~/mimic-build` tree. No new directories/downloads/ports/
  services; restore unchanged.
- 2026-12-24 23:45 JST: crash-capture + startup-guard build
  (`build-crash-guard.log`, lint+test+assemble green, 48 unit tests;
  GIT_COMMIT=1b3a8552c6b1 baked into BuildConfig; APK 154,925,568 B,
  sha256 f4309fae…62b0d8, fp16 GLR + solver assets regenerated with
  harness venv python on PATH) in existing `~/mimic-build` tree;
  source tarball refreshed (`mimic-src.tgz`). No new directories/
  downloads/ports/services; restore unchanged.
- 2026-12-25 08:04 JST: README rework (research-led main README,
  ENGINEERING.md, docs/ai-research.md; 7 UI design screenshots
  copied into repo docs/assets/ui/). Docs-only, no pop-os build or
  harness run; no new directories/downloads/ports/services on pop-os;
  restore unchanged.
- 2026-12-26 13:14 JST: T1 corpora acquisition (§7): new
  `~/mimic-harness/t1-corpora/` 1,880,387,826 B - Emozionalmente
  (CC BY 4.0) 1,290,759,667 B + CaFE 48 kHz (CC BY-NC-SA 4.0,
  local-only `cafe-nc/`) 589,628,159 B, zip + extracted + licence
  snapshot + consumption log each; md5/sha256 verified on pop-os.
  EmoDB not downloaded (record licence CC BY 4.0, not CC0 - gate).
  Downloaded via dev-VM staging + rsync after pop-os direct proved
  ~0.55 MB/s; staging copy remains on the VM. Disk 929G / 106G used /
  776G avail. Nothing deleted except this round's own partial
  direct-download files on pop-os; restore `rm -rf
  ~/mimic-harness/t1-corpora` (covered by §2 restore).
- 2026-12-26 13:38 JST: sensory baseline formal re-run on pop-os
  full phase2 tree (train 1001-1080 / eval 1081-1091): waited
  ~47 min for CI to clear (load peak 21.0, 5 Workers; started at
  load1 1.38 / Worker 0), ran nice -n 10 with BLAS threads capped
  at 4, ~3 min wall; CI returned mid-run, unaffected. New files
  in `~/mimic-harness/`: `streaming_consistency.py`,
  `sensory_metrics.py`, `make_sensory_baseline_plot.py` (synced
  from repo), `sensory_formal_20261226.{json,csv,log}`, derived
  cache `streaming_consistency_cache.pkl` (82 MB). Restore covered
  by §2 (`rm -rf ~/mimic-harness`).
- 2026-12-26 13:51 JST: T1 acquisition round 2 (§7, Kiji-approved
  Tier A/B rule): new `t1-corpora/emodb/` 87,706,954 B (EmoDB
  CC BY 4.0 Tier A, Zenodo 7447302 v1.3.0, zip + extracted +
  licence snapshot + consumption log, split hash-frozen);
  `t1-corpora/cafe-nc/` replaced with CaFE v1.1 (CC BY-NC-SA 4.0
  Tier B test-only, Zenodo 1478765) 586,502,871 B and the v1.0
  copy deleted on pop-os and in VM staging after file-level diff
  verification (156 actor-11/12 swap files + 01-D-2-6.wav updated
  + changelog added; v1.0 re-fetchable from Zenodo 1219621, hashes
  in download ledger). `t1-corpora/` total 1,964,969,492 B,
  8,408 files; md5/sha256 re-verified on pop-os. Downloaded and
  inventoried on the dev VM (CI busy: 4 Workers, load1 17.15 at
  start), light rsync only to pop-os (nice 10 / ionice idle);
  runners untouched. Disk 929G / 105G used / 777G avail. Restore
  `rm -rf ~/mimic-harness/t1-corpora` (covered by §2 restore).
- 2026-12-26 14:02 JST: Tier A audio retrain
  (exp-tier-a-audio-retrain): new `~/mimic-harness/tier_a_cache/`
  (rich-feature cache for Emozionalmente+EmoDB train splits,
  ~13 MB JSON, derived from Tier A CC BY data, local only),
  `tier_a_audio_retrain.py` synced from repo, `tier_a_results.json`,
  `tier_a_run.log`. Ran 3 nice-10 workers (extraction 32 s, total
  113 s) while CI was busy (load1 ~9 at start); runners untouched.
  Consumption logs beside Emozionalmente/EmoDB updated (train
  partitions only; dev/test untouched). Restore covered by §2.
- 2026-12-26 23:33 JST: Phase 1 representation audit
  (results/representation-audit/): new
  `~/mimic-harness/openxr_mapper/` (2,719,650 B; official
  google/gnm-expression-mapper-v4 rev 90363294 model.tflite +
  metadata.json + checksums.sha256, downloaded on the dev VM,
  sha256 verified against upstream checksums, scp to pop-os),
  `~/mimic-harness/representation_audit_out/` (210,051,049 B;
  per-clip arm features for CREMA-D/RAVDESS, derived, local only),
  `representation_audit.py` synced from repo harness/,
  `representation_audit.log`. Ran nice-10, 4 threads, CI runners
  idle throughout; no installs. Restore:
  `rm -rf ~/mimic-harness/openxr_mapper
  ~/mimic-harness/representation_audit_out
  ~/mimic-harness/representation_audit.py
  ~/mimic-harness/representation_audit.log` (covered by §2 restore).
