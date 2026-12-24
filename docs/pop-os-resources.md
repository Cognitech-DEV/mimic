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
| `.venv/` | 1,158,492,612 B | Python 3.12.3 venv, 12,962 files; packages in §3 |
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
flatbuffers 25.12.19, sounddevice 0.5.6, requests 2.34.2.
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
4.4M, docs/scripts. pop-os has no `git-lfs`; completion runs via
`harness/phase2_lfs_download.py` (media.githubusercontent.com,
size+sha256 verified per object). Download log and final counts are
appended in §6 when done.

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

## 6. Change log

- 2026-12-24 12:01 JST: ledger created (phase 2 pair 1A). Baseline
  above. Phase-2 LFS completion + full extraction started;
  increments appended below on completion.
- 2026-12-24 12:0x JST: debug-log export + NNAPI three-delegate
  build (`:app:lintDebug :app:testDebugUnitTest :app:assembleDebug`)
  in existing `~/mimic-build` tree; APK copied out to dev workspace.
  No new directories, downloads, ports, or services; build outputs
  under `~/mimic-build/mimic-repo/app/` covered by §1 restore.
