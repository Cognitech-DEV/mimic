# Debug log lifecycle (schema v2, 2026-12-24)

On-device JSONL (`core/DebugLog.kt`), exported as one file from the
Benchmark or Settings tab. Purpose: a returned log must answer, on
its own, **which build** produced it, **when calibration happened**,
and **where each session starts/ends with what configuration** —
the v1 log mixed old sessions under an unchanging version number
and could not.

## Identity stamps (every event)

`type`, `seq` (monotonic, survives process death and log clear),
`session_id` (one per app session), `ts_ms` + `iso`,
`schema_version`, `build_id` (`<git-commit>-<build-time-ms>`),
`build_git_commit`, `build_time_ms`, `app_version_name`,
`app_version_code` (monotonic by default; see `app/build.gradle.kts`).

## Events

| Event | When | Key fields |
|---|---|---|
| `app_start` | activity create, once per session | device, build, calibration present/enrolled/format/file mtime, `previous_session_id`, `previous_session_closed` (false = previous process killed) |
| `app_end` | activity finishing | reason, duration_ms |
| `calibration_start` / `calibration_end` | enrollment start / save, fail, or abandon | calibration_id, backend, target_sec, duration_ms, success, enrollment_version, face_subwindows, audio_segments, failure_reason |
| `calibration_rejected` | stale/corrupt `calibration.bin` found | detected_format, expected_format, file bytes/mtime, source screen |
| `live_session_start` / `live_session_end` | Live source start / dispose | live_session_id, backend, requested vs actual delegate, overlay, calibration_enrolled; end adds aggregates (frames, fps, emotion distribution, sync quality) |
| `overlay_change` | overlay dropdown | live_session_id, from/to overlay |
| `benchmark_start` / `benchmark_end` | Record session / Stop (end recorded even with 0 frames) | benchmark_session_id, backend, requested vs actual delegate, fallback_reason, precision, fps/latency/thermal series, verdict |
| `backend_switch` / `delegate_change` | any selector | screen, from/to |
| `delegate_fallback` | requested delegate unavailable | backend, requested/actual, reason |
| `model_load` | face/emotion model init | backend, model asset, precision fallback, solver loaded, success, duration_ms |
| `log_cleared` | Settings clear | cleared count + time range (seq keeps rising) |
| `crash` | uncaught Java/Kotlin exception (handler, fsync, bypasses collection gate; imported next launch) | crash_id, thread_name/id, exception_class/message, capped stack_trace with causes, collecting, recent_events (last lifecycle events), build stamps |
| `breadcrumb` | immediately before risky native ops (GLR/MediaPipe delegate+interpreter create/close, calibration save), fsynced, bypasses gate | operation, backend, requested_delegate, precision |
| `startup_safe_mode` | previous launch died before the stable mark | decision, unstable_count, from/to backend+delegate, quarantined_files |
| `state_quarantined` | corrupt/oversized state file renamed aside at startup | file, quarantined_as, reason |
| `export_header` | export; first line of the file, also appended to the stored log | device/build/calibration status, coverage: event_count, first/last seq + timestamps, session_ids, type_counts, event_count_including_export |

## Privacy

Measurements and aggregates only. Never camera frames, audio,
landmarks, calibration baseline values, or identity information.
Stored app-private, size-capped (2 MB rotation), clearable in
Settings; leaves the device only via the user-driven share sheet.

## Collection gate (Kiji, 2026-12-24)

Nothing is recorded by default. Settings and Benchmark share one
two-state control: **Start collecting** begins a segment
(`collection_start`, carrying the device/build/calibration snapshot
so the segment is self-contained), the UI shows elapsed time and
event count while collecting, and **Stop & export** records
`collection_end` and exports only that segment (seq range from
`collection_start`), never older sessions. Events outside a segment
are dropped, except `export_header`/`log_cleared` written by the
export/clear paths themselves. Clear is refused while collecting.
An unmatched `collection_start` at init (process killed
mid-collection) resumes the segment. `export_header` carries
`segment_start_seq` plus coverage of the segment only.

## Crash capture + startup guard (2026-12-24)

Kiji: the app crashed and then would not open. Two mechanisms:

- **Crash record.** An `UncaughtExceptionHandler` (installed before
  any risky init) persists a `crash` event — thread, exception,
  capped stack trace, build identity, last lifecycle events — to
  `mimic-last-crash.jsonl` with fsync, bypassing the collection
  gate, then delegates to the previous handler. The next launch
  imports it into the log (deduped by `crash_id`); `app_start`,
  `collection_start` and `export_header` carry a flat
  `previous_crash_*` summary, and exports always merge
  crash/breadcrumb/startup events even outside the collection
  segment. Recovery flow: reopen the app, export the log, send it.
- **Native crashes** (SIGSEGV inside a GPU/NNAPI delegate or
  interpreter) cannot be caught by any Java handler. `breadcrumb`
  events are therefore flushed to disk (fsync) immediately before
  delegate/interpreter creation and close, so the last breadcrumb
  names the operation that died.
- **Startup guard** (`StartupGuard.kt`): a startup-in-progress
  marker is committed before UI composition (Live immediately
  restarts the persisted backend+delegate) and cleared after 10 s
  stable. If it is still set at the next launch, the previous
  launch died early: persisted backend/delegate reset to
  MediaPipe + CPU-XNNPACK; a second consecutive unstable launch
  also quarantines `calibration.bin` and the debug log (renamed
  aside, never deleted). Every launch validates `calibration.bin`
  (size bounds + decode + finite values) and the debug log
  (half-written lines dropped, oversized file quarantined);
  Settings getters are type-corruption-safe; calibration save is
  atomic (tmp + rename). State files must never make the app
  unopenable. Safe-mode actions show a notice in Settings.
