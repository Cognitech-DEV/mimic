# Security Policy

Mimic processes camera data entirely on-device and has no backend, no
accounts, and no telemetry. The main security surfaces are the Android app
itself, its dependencies, and the CI/release pipeline.

To report a vulnerability, please use GitHub's private vulnerability
reporting for this repository (Security tab -> Report a vulnerability)
rather than opening a public issue. We aim to acknowledge reports within
7 days.

Release signing keys are held by Cognitech maintainers and injected into CI
as encrypted secrets only for tagged releases. Verify downloaded APKs
against the `SHA256SUMS` file published with each GitHub Release.
