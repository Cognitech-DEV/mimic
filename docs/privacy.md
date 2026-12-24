# Privacy

Mimic is designed so that privacy is a property of the architecture, not a
policy promise:

- **On-device only.** Camera frames, landmarks, and expression data are
  processed on the phone. The MVP has no backend and makes no network calls
  except optional asset downloads from pinned upstream URLs.
- **No account, no telemetry.** No analytics SDKs, no crash reporting
  phone-home, no identifiers.
- **One permission.** Camera. Nothing else is requested by the MVP.
- **Identity data is biometric-sensitive.** When personal identity fitting
  ships (v1.0.0), the 253-dimension identity vector is stored only on the
  device by default, is deletable in-app, and cloud fitting requires
  explicit opt-in consent with a plain-language disclosure of what is sent
  (photos for fitting), where, and how long it is retained.
- **Exports are user-initiated.** Video and blendshape-curve exports happen
  only when the user taps export, to a destination the user picks.

## Debug log export (2026-12-24)

For real-device development data, the app keeps an on-device debug
log (`core/DebugLog.kt`, schema v2 — see `docs/debug-log.md`):
structured JSONL lifecycle events (app/calibration/Live/benchmark
start+end pairs, backend/delegate switches and fallbacks, model
loads), each stamped with a monotonic `seq`, `session_id`, and build
identity (git commit + build time + version), plus an export header
with device info and coverage range/counts. It never records camera
frames, audio, landmarks, calibration baseline values, or identity
information, and it leaves the device only when the user taps
**Export debug log** (Benchmark or Settings tab) and picks a
destination in the share sheet. The log is size-capped, stored in
app-private storage, and clearable in Settings.

Crash records stay on-device under the same contract: stack traces,
thread/exception labels, and lifecycle event names only — no frames,
audio, landmarks, or identity — exported only by the user's share
action. Breadcrumb/startup-safety events bypass the collection gate
so a crash outside a collection segment still leaves a record.
