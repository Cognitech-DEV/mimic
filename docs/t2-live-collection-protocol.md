# T2 live collection protocol: real people, phone conditions

Date: 2026-12-26. Purpose: a Japanese/Chinese audio-visual
certification set collected under the conditions Mimic actually runs
in (front camera, arm's length, home lighting, glasses, uncalibrated
first use), because no existing corpus provides that (see
`results/sample-expansion/t1-corpus-survey.md`) and acted-corpus
numbers do not match perceived quality. Sizing basis:
`results/sample-expansion/power-analysis.md`.

This protocol is written to be executed as-is. Anything marked
**DECIDE** needs Kiji's call before recruitment starts.

## 1. Participants: how many, who

- **Recruit 60 adults** (hard floor 48; stretch 80 if the
  calibrated-vs-uncalibrated delta is the headline claim). Rationale:
  actors, not clips, set precision. 60 people x ~40 scored clips =
  ~2,400 clips, cluster-honest CI ~+/-2.1-3.1 pt; 30 people with
  double clips each is strictly worse. See power analysis S.4-5.
- **Adults only, 18+.** Children are explicitly excluded: minor
  consent (guardian consent + assent, school/family complications,
  stricter biometric handling) is out of scope for this round, and
  Mimic's current claims do not cover children. Do not record
  bystanders; if a child enters frame, pause and delete that segment.
- Language strata: **30 Japanese-native, 30 Mandarin-native**
  (resident in Japan is fine; record native language + years in
  Japan). Optional third stratum (English-native, 12-20) only if
  recruitment is easy; do not dilute the two main strata below 24
  each. Report results per stratum, never only pooled.
- Balance within each stratum: gender ~50/50; age bands 18-29 /
  30-44 / 45-60 / 60+ with at least 4 per band per stratum;
  glasses wearers >= 1/3 (they are a condition, not an edge case);
  include facial hair, makeup/no-makeup as they come — record, do
  not exclude. Exclude only: inability to consent, conditions
  preventing sitting/reading tasks, professional actors as a
  majority (a few are fine; flag them — acted skill is a covariate).
- Recruitment: personal network + community postings. **DECIDE**:
  compensation (flat thank-you payment/gift, same for all, not
  contingent on completing every task; state amount in consent).
  Avoid recruiting direct reports / anyone who may feel unable to
  refuse; if colleagues join, consent is collected by someone who is
  not their manager.

## 2. Session design (per person, ~45 minutes total)

One session, participant's own phone if it runs the app, else a
study phone (record device model either way; aim >=3 device models
across the cohort, no model >50%). Seated, phone on stand or held —
record which; half the cohort each if possible.

Scored clips: **40 per person** = 6 classes, as balanced as tasks
allow, plus unscored warm-up. A "clip" = one prompted item, 3-6 s,
scored once by the frozen model configuration. Two task families:

### A. Scripted prompts (24 clips: 6 classes x 4)
Semantically neutral sentences read in the prompted emotion, so
lexical content does not leak the label. Prepare 8 neutral sentences
per language (Japanese, Mandarin), matched for length; each person
reads 4 sentences x 6 emotions, sentence-emotion pairing rotated by
Latin square across participants. Prompt shows emotion word +
one-line scenario ("as if you just heard ..."), never a face to
imitate. Order randomised per person; NEU items interleaved, not
blocked first (except one warm-up NEU, unscored).

### B. Elicited / conversational tasks (16 clips)
Closer to real use; labels from self-report + annotators (S.5).
- Recall-and-tell (6): "Tell me about a recent time you felt
  [happy / angry / sad / afraid / disgusted / calm]" — 20-30 s each,
  scored on pre-declared 4 s windows (first voiced window after
  2 s), not cherry-picked.
- Dialogue task (6): short role-play exchanges with the facilitator
  (good news, unfair charge, disappointing result, startling noise
  story, spoiled food, routine planning) — participant responds
  naturally; facilitator stays off-camera and emotionally flat.
- Reaction clips (4): brief validated stimulus (image/short clip/
  sound) + immediate verbal reaction. **DECIDE**: stimulus set and
  its licence; keep mild — no distress induction beyond everyday
  annoyance/surprise. Stop rule: participant may skip any item, no
  reason needed, skipped items are missing data, not failures.

FEA and DIS are the hardest to elicit ethically and naturally; expect
scripted items to carry those classes and say so in reporting.
Do not escalate elicitation intensity to chase balance.

## 3. Condition matrix (within-person, counterbalanced)

Every participant covers the core matrix so conditions are paired
within person; order counterbalanced across participants.

| Factor | Levels | Allocation |
|---|---|---|
| Calibration | calibrated / uncalibrated | **half the scored clips each**; uncalibrated block first for half the cohort (cold-start realism), calibrated-first for the other half (order effect estimable). Calibration = standard in-app enrollment, timed. |
| Lighting | bright frontal / dim / backlit (window behind) | scripted block split across 3 lighting setups; record lux approx. via phone sensor or fixed descriptions + photo of setup (no participant face in setup photo without separate consent) |
| Distance | ~30 cm / ~50 cm / ~80 cm | rotate across blocks; measure with tape, record actual |
| Glasses | own glasses on / off | glasses wearers: half clips each; non-wearers: no fake glasses (record as n/a) |
| Head pose | frontal / slight turn (~20 deg) while speaking | scripted items only, prompted |
| Audio environment | quiet room / mild background (TV/music at low volume, other room) | dialogue block in mild noise for half the cohort |

Do not full-factorial this (40 clips cannot fill it). Pre-declare
the allocation table before collection; analyse main effects paired
within person, interactions as exploratory only.

## 4. Holdout discipline (non-negotiable)

- Split **by person**, stratified by language/gender/age/glasses:
  **Certification set: 40 people** (20 JP + 20 ZH), untouched until
  a configuration is frozen; **Development set: 20 people** for
  pipeline debugging, threshold sanity, annotator training.
- Assignment is randomised and sealed (hash of participant IDs +
  seed recorded) **before** any model output is seen. Nobody moves
  between sets after seeing results. A certification run consumes
  the set for that configuration decision; repeated peeking turns it
  into development data — log every run (date, config hash, who ran
  it) in the consumption log, same as corpora.
- Model, fusion weights, calibration procedure, and scoring windows
  are frozen and hashed before the certification run. Any change
  after seeing certification results requires a new certification
  cohort or a pre-declared second split.

## 5. Labels: self-report + third-party annotation

- **Intended label** (scripted) and **self-report** immediately after
  each elicited item: participant picks 1 of 6 + "mixed/other" and
  intensity 1-5, on paper/tablet, before seeing any model output.
  Model output is never shown during collection (no feedback loop).
- **Third-party annotation**: 3 independent annotators per clip,
  native speakers of the clip's language, blind to intended label,
  self-report, model output, and each other. Annotate AV together
  (primary), with audio-only and muted-video passes on a 25%
  subsample to estimate modality-specific label ceilings.
- Agreement targets: Fleiss' kappa >= 0.60 on scripted clips,
  >= 0.40 on elicited clips (published categorical emotion kappa is
  often 0.27-0.48, so these are stretch-but-honest targets). Report
  kappa per task family and per class; if elicited kappa < 0.30,
  elicited labels are reported as exploratory, not certification.
- Arbitration: majority label = reference for certification scoring;
  1-1-1 splits and "mixed/other" majorities are excluded from the
  primary score and reported as their own category (count + model
  distribution). Self-report vs annotator disagreement is analysed,
  not suppressed: score against annotator majority (primary) and
  against intended/self-report (secondary), publish both.
- Annotators: paid, trained on development-set clips with a written
  guide + examples; drift check every ~500 clips (re-annotate a
  fixed probe set); annotators never annotate people they know.

## 6. Privacy, consent, storage

Face + voice are biometric identifiers. Treat the dataset as
sensitive personal data under Japan's APPI (and PIPL/GDPR if any
participant's status triggers them — **DECIDE** with counsel if
recruiting beyond Japan residents).

Consent form (Japanese + Chinese versions, plain language) must state:
- Purpose: evaluating/improving Mimic emotion recognition research;
  whether clips may be used for model **training** as well as
  evaluation (separate opt-in checkbox; default evaluation-only).
- What is recorded: face video, voice audio, app debug log,
  demographics listed in S.1, self-reports. No location, no contacts.
- Where it lives: encrypted local storage on the study host only;
  no cloud upload, no third-party sharing, no public release of raw
  clips; aggregate statistics may be published. Named data custodian.
- Retention: **DECIDE** period (suggest: raw clips deleted within
  24 months of collection or on withdrawal, whichever first;
  derived features/aggregates retained per opt-in).
- Withdrawal/deletion right: withdraw anytime without penalty,
  compensation kept; deletion executed within 14 days and confirmed
  in writing; already-published aggregates cannot be retracted
  (say this plainly).
- Risks: re-identification from face/voice if data leaked; emotion
  inference is probabilistic, not a judgement of the person; no
  employment/insurance/education decisions will use this data.
- Separate opt-ins: (a) training use, (b) showing short clips in
  internal presentations, (c) any public demo use. Default all off.
- Contact for questions/complaints independent of the facilitator.

Handling: participant IDs are random codes; the ID<->identity key is
stored separately, encrypted, custodian-only. Clips named by code +
item, never by name. Access list named in advance; every access
logged. Backups encrypted, same rules. Annotators see clips through
a local viewer, no downloads, watermarked sessions if feasible.
Debug logs follow existing policy (measurements/aggregates only, no
frames/audio/landmarks) — verify the collection build still honours
`docs/debug-log.md` before the first session.

## 7. Equipment and app logging

- Phone: participant's own preferred (realism), minimum Android
  version / camera spec **DECIDE** and recorded; study phones as
  fallback. Front camera, app in normal Live mode, frozen build.
- Record per session: device model, OS, app build_id, backend
  (MediaPipe/GNM), delegate actually used, calibration status and
  enrollment duration, fps, dropped frames, A/V skew
  (AlignmentReport), lighting/distance/glasses block metadata.
  Use the app debug log collection gate: Start collecting at session
  start, Stop & export at end; the exported segment travels with
  the session record. Check `collection_start` snapshot matches the
  session sheet before the participant leaves.
- Ground-truth capture: facilitator records item boundaries with a
  tap-marker in the session sheet app / timestamped log; do not rely
  on post-hoc segmentation. Simultaneously record a backup audio
  track (separate recorder, consent-covered) for annotation if
  phone audio fails — delete backups after annotation QC.
- Environment kit: phone stand, tape measure, dimmable lamp,
  lux app, printed prompts + self-report sheets, consent forms,
  compensation receipts.

## 8. Quality checks and exclusion rules (pre-declared)

Check within 48 h of each session; re-contact only for technical
re-record with fresh consent if a whole block is lost.

Exclude a **clip** (log reason, report counts) if: face not detected
for >30% of frames; audio clipping/silence (VAD voiced <1 s);
wrong item read; interruption/by-stander voice or face; marker
timestamps missing. Exclude a **participant** only if >50% of clips
are excluded or consent is withdrawn. Never exclude because the
model was wrong, the expression was "weak", or annotators disagreed
(those are data; S.5 handles them). Exclusion is applied blind to
model output, by someone who has not seen per-clip predictions.

QC metrics reported with results: exclusion rate by condition
(lighting/distance/glasses), face-detection rate, fps distribution,
A/V skew, calibration enrollment success/time, annotator kappa,
label distribution vs intended. A condition with >20% exclusions is
a product finding, not a footnote.

## 9. Analysis and reporting

Primary: 6-class accuracy + UAR on certification set, annotator-
majority labels, cluster bootstrap by participant (2,000 resamples),
per language stratum and pooled. Secondary: per-class recall with
CIs; face-only / audio-only / fused (fusion reporting is mandatory);
calibrated vs uncalibrated paired delta with cluster-bootstrap CI;
condition main effects (lighting, distance, glasses, noise);
scripted vs elicited; intended-label scoring. Always state:
n people, n clips, exclusions, kappa, ICC estimate, config hash.
Acted-corpus (T1) and live (T2) numbers are reported side by side,
never averaged. No >=80% claim unless the certification CI supports
it on T2 as well as T1 — and even then, claim the interval, not the
point.

## 10. Logistics checklist

1. **DECIDE** items: compensation, retention period, stimulus set,
   device minimum, training-use opt-in wording, custodian name.
2. Ethics review: institutional IRB if available; if none, documented
   internal review + consent-form legal check (APPI) before recruiting.
3. Pilot: 4 people (2 JP, 2 ZH) from development pool; time the
   session, test markers/logging/annotation flow; fix protocol,
   then freeze v1. Pilot data never enters certification.
4. Recruit 60 (+ waitlist 10), schedule, run sessions in 3-4 weeks.
5. Annotate (3x, ~2,400 clips + subsample passes), kappa + arbitration.
6. Freeze config, single certification run, report per S.9,
   consumption log updated, raw-data retention clock started.

Estimated effort: facilitation ~1 h/person incl. setup (60 h),
annotation ~2,400 clips x 3 annotators x ~30 s = ~60 annotator-hours
plus training/QC, analysis ~1 week. The scarce resource is
recruitment and trust, not compute — protect both.
