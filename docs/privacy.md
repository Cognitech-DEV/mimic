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
