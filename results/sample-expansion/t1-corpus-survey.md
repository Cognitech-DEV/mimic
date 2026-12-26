# T1 corpus survey: acted emotion corpora for certification

Date: 2026-12-26. Survey only — nothing was downloaded, and no derived
numbers from any new corpus enter the repo in this round. Every scale /
licence claim below cites a source URL checked for this survey;
anything not verified on an official or primary page is marked
**unverified**. Licence readings are engineering summaries, not legal
advice; NC / agreement corpora need a licence-text read before use.

## Why, and what "certification" must mean

Current licence-clean validation: 76.1% on 902 CREMA-D clips / 11
actors (iid CI +/-2.9 pt; cluster-honest CI much wider, see
`power-analysis.md`). CREMA-D's 91 actors are now all consumed by
development/diagnosis rounds, so it can no longer serve as untouched
held-out data. RAVDESS is CC BY-NC-SA, local evaluation only.

T1 target: >=3,000 clips, >=30 people, CI <= +/-1.5 pt, cross-language
with Japanese preferred. Mimic is audio+video fusion, so T1 splits
into two tiers that must never be conflated in reporting:

- **T1-Audio**: certifies the audio branch (and fusion behaviour with
  face absent). Many corpora, some licence-clean.
- **T1-AV**: certifies face branch + fusion. Few corpora, none
  licence-clean at scale. This scarcity is the central finding.

Mimic 6-class set: NEU / HAP / SAD / ANG / FEA / DIS. Mapping rule:
drop SURPRISE / CALM / BOREDOM / EXCITED / FRUSTRATION / CONTEMPT /
GUILT / ANXIOUS etc. rather than force-mapping them; report the
dropped fraction. (CALM->NEU and JOY->HAP are the only safe merges.)

Licence verdict columns: **Certify** = may we run a frozen model on it
for a certification number? **Repo** = may aggregate metrics (never
clips/fixtures) go in the public Apache-2.0 repo? **Weights** = may
it train weights shipped under Apache 2.0? Conservative rule used
throughout: NC / research-only / agreement corpora = local certify
only, aggregate metrics with attribution, **never** shipped weights,
until the licence text says otherwise in writing.

## Summary table

| Corpus | Lang | Clips / people | Modality | Classes -> 6-class | Licence (verified?) | Certify / Repo / Weights |
|---|---|---|---|---|---|---|
| Emozionalmente | Italian | 6,902 / 431 | audio | 7 (drop SUR) | CC BY 4.0, official | yes / yes / yes* |
| EmoDB | German | 535 / 10 | audio | 7 (drop boredom) | CC0-1.0 (audb/Zenodo; see note) | yes / yes / yes* |
| CaFE | Canadian French | 936 / 12 | audio | 7 (drop SUR) | CC BY-NC-SA 4.0, official | local / aggregate / no |
| TESS | English (CA) | 2,800 / 2 | audio | 7 (drop SUR) | CC BY-NC(-ND?) conflicting, unverified | local / aggregate / no |
| JL-Corpus | NZ English (not Japanese) | 2,400 / 4 | audio | 5 primary, no FEA/DIS | unstated, unverified | no until verified |
| EMOVO | Italian | 588 / 6 | audio | 7 (drop SUR) | unstated "research", unverified | no until verified |
| AESDD | Greek (+EN?) | ~500 / 5-6 | audio | 5, no NEU | CC BY 4.0 claimed by HF script only, unverified | no until verified |
| SAVEE | English (UK) | 480 / 4 male | AV | 7 (drop SUR) | own licence, research, registration | local / aggregate / no |
| MEAD | English (unverified) | 281,400 files / 60 (7 views) | AV | 8 (drop SUR/CON) | Terms of Use: NC research, no redistribution | local / aggregate / no |
| MSP-IMPROV | English (US) | 8,438 turns / 12 | AV | 4 (NEU/HAP/SAD/ANG) | Academic licence signed; commercial US$8,000 | after signing / aggregate / no |
| IEMOCAP | English (US) | 10,039 turns / 10 | AV+mocap | 10 (subset maps) | USC release agreement, internal research | after agreement / aggregate / no |
| EmoVoxCeleb | mostly English, wild | ~118.5k tracks / 1,251 | AV | pseudo-labels, 8 | VoxCeleb CC BY 4.0, copyright stays with owners | no (silver labels) |
| JTES | Japanese | 20,000 / 100 | audio | 4 (NEU/HAP/SAD/ANG) | proprietary / access unverified | pursue, do not count |
| OGVC | Japanese | 9,114 natural + 2,656 acted / 13+4 | audio | Plutchik 10 (subset maps) | research only, NII SRC, no fee | apply / aggregate / no |
| ESD | Chinese + English | 35,000 utt / 20 (10+10) | audio | 5, no FEA/DIS | on request, licence unverified | pursue, do not count |
| CASIA | Mandarin | 12,000? / 4-8 (conflicting) | audio | 6, no DIS (has SUR) | "not free to use", commercial | no |
| CHEAVD 1/2 | Mandarin | 2,322 / 238; 7,030 / 527 | AV, film/TV | 8 (subset maps) | unstated; third-party footage | no |
| CREMA-D (current) | English (US) | 7,442 / 91, all consumed | AV | exact 6 | ODbL 1.0 + DbCL 1.0, official | dev only now / yes / caution* |
| RAVDESS (current) | English (NA) | 1,440 speech / 24 | AV | 8 (drop SUR/CALM->NEU) | CC BY-NC-SA 4.0, official | local dev / aggregate / no |

\* CC0/CC-BY training into Apache-2.0 weights still needs attribution
notices shipped with the weights; ODbL has share-alike for derivative
databases — whether trained weights are a derivative database is
unresolved, keep CREMA-D out of shipped-weight training until decided.

## Per-corpus notes

### Emozionalmente (Italian, audio) — T1-Audio primary
6,902 samples, 431 amateur actors, 18 sentences, Big Six + neutral,
16 kHz WAV, mean 3.81 s, non-professional recording equipment, human
validation UAR 66% (5 ratings/clip), speaker-independent split
provided. Licence CC BY 4.0 on the official OpenSLR page.
Sources: https://www.openslr.org/161/ ;
https://audeering.github.io/datasets/datasets/emozionalmente.html
Fit: the only corpus found that is simultaneously large, many-actor
(m~16, clustering-friendly), licence-clean, and class-complete.
Crowdsourced amateur acting + home recording is arguably *closer* to
phone conditions than studio corpora. Drop SURPRISE (~1/7, exact
per-class counts unverified until download). Size ~0.58 GB per a
secondary index (unverified); confirm on Zenodo record before fetch:
https://zenodo.org/records/12616095 (linked from OpenSLR page).

### EmoDB (German, audio) — T1-Audio secondary
535 validated samples (of ~800 recorded), 10 actors (5F/5M), 10 German
sentences, 7 emotions incl. boredom, anechoic chamber, 16 kHz.
Zenodo v1.3.0 zip is 40.0 MB; EmoDB 2.0 (adds EGG + ambiguous
samples) 111.4 MB. Licence: audb lists CC0-1.0 and a redistributable
subset describes EmoDB as CC0-1.0; the Zenodo page text fetched for
this survey did not itself display the licence field, so treat CC0 as
**verified via audb, re-confirm on the Zenodo record at download**.
Sources: https://zenodo.org/records/7447302 ;
https://audeering.github.io/datasets/datasets.html
Fit: small and studio-clean, but a second language and licence-clean;
use as cross-language sanity tier, not as a precision tier (10 actors).

### CaFE (Canadian French, audio)
936 samples, 12 actors (6F/6M), 6 sentences, 6 basic + neutral, two
intensities, 192 kHz/24-bit original + downsampled version.
CC BY-NC-SA 4.0 on the official Zenodo record.
Source: https://zenodo.org/record/1219621
Fit: third language, but NC-SA => local certification + aggregate
metrics only, no shipped weights. Download size unverified (192 kHz
version will be large; take the 48 kHz version if offered).

### TESS (English, audio)
2,800 clips, **2 female actors** (26 and 64), 200 target words in
"Say the word ___", 7 emotions. Licence reports conflict: CC BY-NC
4.0 (Borealis, per a review) vs CC BY-NC-ND 4.0 (per another paper);
official Borealis record not fetched => **unverified**, and ND would
bar derivative fixtures. DOI 10.5683/SP2/E8H2MF cited in literature.
Fit: 2 actors = useless for actor-generalisation certification
regardless of clip count. Exclude from T1; at most a smoke test.

### JL-Corpus (NZ English — correction)
Despite the name, this is **New Zealand English**, not Japanese:
2,400 recordings, 4 actors, 5 primary emotions (angry/sad/neutral/
happy/excited) + 5 secondary; no FEA/DIS. Distributed via Kaggle;
no licence text found => **unverified**. Exclude.
Source: https://services.isca-speech.org/iscapad/iscapad.php?module=category&id=2477&back=p,321

### EMOVO (Italian, audio)
588 utterances (6 actors x 14 sentences x 7), 48 kHz. Original site
voice.fub.it; a mirror README says "open-source license, research
purpose, contact the author" — no licence text => **unverified**.
Redundant with Emozionalmente (same language, far fewer actors).
Exclude unless licence is clarified and a studio-Italian contrast is
wanted.

### AESDD (Greek, audio)
~500 utterances, 5-6 actors (sources conflict), 5 emotions
(ANG/DIS/FEA/HAP/SAD — **no NEU**, so it cannot certify the 6-class
set), Greek with some English material per later papers. A Hugging
Face dataset script asserts CC BY 4.0; the official page was not
verified => **unverified**. Exclude from T1 (no NEU, tiny actor pool).

### SAVEE (British English, AV)
480 utterances, 4 male actors (27-31), 7 emotions, 44.1 kHz audio +
60 fps video, blue face markers (markers may perturb landmark /
blendshape pipelines — a real confound for face-branch numbers).
"Available free of charge for research purposes", registration +
own licence agreement, manual verification, allow a couple of days.
Audio dataset size 259.15 MiB per TFDS; AV size unverified.
Sources: https://personalpages.surrey.ac.uk/p.jackson/SAVEE/Download.html ;
https://cvssp.org/savee/Register.html ;
http://kahlan.eps.surrey.ac.uk/savee/Database.html
Fit: AV sanity check only (4 actors, all male, markers). Never a
precision tier.

### MEAD (AV) — T1-AV primary, with licence limits
60 actors, 8 emotions x 3 intensities, 7 camera views, 1920x1080,
281,400 clips counting all views (so ~40k unique performances;
front view only is the usable certification subset). Terms of Use:
non-commercial research only, no redistribution, access by approved
request (per distribution-page summaries; the Terms PDF itself was
not fetched => read it before applying). Language of sentences
unverified in sources fetched (assumed English, confirm).
Sources: https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123660698.pdf ;
https://github.com/uniBruce/Mead
Fit: the only AV corpus with >=30 actors and full class coverage
that is obtainable at all. Subsample front view, balance classes,
cap clips/actor (e.g. 60 actors x 40-60 clips = 2,400-3,600) to
limit clustering. NC => local certification, aggregate metrics in
repo with attribution, no shipped weights, no clip redistribution.
Download volume: unverified, expect tens of GB for full release;
request front-view subset if the form allows, else fetch per-actor
archives selectively. Do not download before Terms are read.

### MSP-IMPROV (English, AV)
12 actors, dyadic improvisation, 8,438 speaking turns (652 target
sentences), 4 target emotions (HAP/SAD/ANG/NEU — no FEA/DIS).
Academic licence: signed form by research-group director, emailed
to Prof. Busso from institution address; commercial licence
US$8,000 via UT Dallas. Official page verified.
Source: https://www.lab-msp.com/MSP/MSP-Improv.html
Fit: naturalistic dyadic AV is valuable as a *domain-shift probe*,
but 12 actors + 4 classes cannot be the T1-AV certification tier.
Apply only if the probe is wanted; signing authority is Kiji's call.

### IEMOCAP (English, AV + mocap)
10 actors, 5 dyadic sessions, ~12 h, 10,039 turns, 10 emotion
categories, scripted + improvised. Access by USC SAIL release
agreement; internal research, no commercial use (per secondary
summaries; agreement text not fetched => unverified detail).
Fit: same verdict as MSP-IMPROV, with fewer actors. Optional probe,
not T1. Kappa note: categorical agreement is low (Fleiss ~0.27 all
turns per secondary source) — label noise ceiling applies.

### EmoVoxCeleb (wild AV, pseudo-labelled)
VoxCeleb face-tracks (~118.5k, 1,251 speakers) with frame-level
emotion predictions from a face classifier — silver labels, heavily
neutral-skewed. VoxCeleb licence CC BY 4.0 for the dataset, copyright
remains with original video owners.
Source: https://arxiv.org/pdf/1808.05561
Fit: **not certification data** (labels are another model's output;
certifying against them measures agreement with that model). Possible
future pre-training / robustness material only, with rights caution.

### Japanese options: JTES, OGVC (both audio-only)
- **JTES**: 20,000 utterances, 100 speakers (50F/50M), 200
  Twitter-derived sentences, 4 emotions (joy/anger/sad/neutral — no
  FEA/DIS), ~5 s, 48 kHz. Scale and speaker count are ideal for
  Japanese audio; but access route and licence are **unverified**
  (one index lists it as proprietary). Do not count it until the
  distributor and terms are confirmed in writing.
- **OGVC**: spontaneous game voice-chat Japanese 9,114 utterances /
  13 speakers with Plutchik labels + acted re-readings 2,656 / 4
  professional actors. Distributed by NII Speech Resources
  Consortium, research purpose only, no fee, 2 DVD (or download —
  unverified), documents in Japanese. Official page verified:
  http://research.nii.ac.jp/src/en/OGVC.html
  Fit: apply for OGVC as the Japanese audio probe (natural speech is
  a feature for domain shift; label mapping from Plutchik categories
  needs a documented subset rule). 13+4 speakers is below the
  30-actor floor, so it complements, never replaces, T1-Audio.
- No Japanese **audio-visual** acted corpus with clear licensing was
  found. That gap is precisely what T2 live collection fills.

### Chinese options: ESD, CASIA, CHEAVD
- **ESD**: 10 native Chinese + 10 native English speakers, 350
  parallel utterances each, 5 emotions (NEU/HAP/ANG/SAD/SUR — no
  FEA/DIS), 29 h total. Access on request; licence **unverified**.
  Source: https://arxiv.org/pdf/2105.14762v1
- **CASIA**: Mandarin acted, 6 emotions incl. surprise, no DIS;
  speaker/clip counts conflict across sources (4 speakers x 500 x 6
  vs 8 speakers / 7,200); described as commercially available / "not
  free to use". Exclude.
- **CHEAVD / CHEAVD 2.0**: Mandarin AV segmented from films/TV,
  2,322/238 and 7,030/527. Third-party footage rights + unstated
  licence => exclude from certification and from any repo-derived
  material.
Chinese certification therefore also depends on T2 (Mandarin
participants) unless ESD terms are clarified.

### Current corpora (for the record)
- **CREMA-D**: 7,442 clips / 91 actors, exact Mimic 6 classes,
  ODbL 1.0 + DbCL 1.0, ~7.55 GB clone. Licence-clean but
  statistically consumed: keep for development/regression, never
  again as untouched validation.
  Source: https://github.com/CheyneyComputerScience/CREMA-D
- **RAVDESS**: 24 actors, 1,440 speech audio files (7,356 files /
  24.8 GB all modalities incl. song), CC BY-NC-SA 4.0, commercial
  licence purchasable. Local development only, per AGENTS.md.
  Source: https://zenodo.org/record/1188976

## Selected T1 combination

| Tier | Corpus | Clips used* | People | Language | Licence posture |
|---|---|---:|---:|---|---|
| T1-Audio primary | Emozionalmente (drop SUR) | ~5,900 | 431 | Italian | CC BY: repo aggregates + weights OK w/ attribution |
| T1-Audio secondary | EmoDB (drop boredom) | ~460 | 10 | German | CC0 (re-confirm): same |
| T1-Audio probe (NC) | CaFE (drop SUR) | ~800 | 12 | French | NC-SA: local + aggregate only |
| T1-Audio probe (JP) | OGVC acted+natural subset | TBD by label rule | 17 | Japanese | research only: local + aggregate |
| T1-AV primary | MEAD front view, balanced cap | 2,400-3,600 | 60 | English (verify) | NC Terms: local + aggregate, no weights |
| T1-AV sanity | SAVEE | ~410 (drop SUR) | 4 | English (UK) | research licence: local + aggregate |

\* "Clips used" after 6-class mapping are estimates from class counts,
**unverified** until each corpus is downloaded and inventoried.

Against target: T1-Audio licence-clean core = ~6,360 clips / 441
people / 2 languages — exceeds >=3,000 / >=30 with cluster-honest CI
~+/-1.2-1.4 pt (power analysis). T1-AV = 60 people, 2,400-3,600
clips, but NC-licensed and cluster-honest CI +/-1.8-2.9 pt; the
+/-1.5 pt goal is **not** honestly reachable for AV from existing
corpora — T2 live data is the long-term AV certification tier.
Japanese is covered only as an audio probe (OGVC) until JTES terms
are clarified; Japanese AV certification comes from T2. Anyone
quoting a single "T1 accuracy" across tiers is misreporting: report
per tier, per corpus, with actors/clips/ICC/CI.

## Acquisition plan (order, sizes, gates)

1. **Emozionalmente** (~0.58 GB unverified): fetch from Zenodo/OpenSLR,
   verify CC BY on record, inventory per-class counts, freeze a
   speaker-disjoint certification split *before* any model run
   (use provided split's test partition as untouched; dev partition
   may be used for pipeline debugging only, then declared consumed).
2. **EmoDB** (40 MB): Zenodo v1.3.0; re-confirm CC0 on record.
3. **CaFE** (size unverified; prefer 48 kHz): Zenodo; NC-SA handling,
   local-only directory, aggregate-only reporting.
4. **OGVC**: apply via NII SRC (research-only, no fee); Japanese
   documents; allow lead time. In parallel, enquire JTES distributor
   + terms in writing; no download until answered.
5. **MEAD**: read Terms of Use PDF first; apply for access; fetch
   front-view only if possible (full release volume unverified,
   likely tens of GB — do not bulk-download on spec). NC handling.
6. **SAVEE**: register (manual verification, days); research licence.
7. **MSP-IMPROV / IEMOCAP**: only on Kiji's decision (signed
   agreements; MSP commercial alternative US$8,000). Not required
   for T1 target.
8. **Do not download**: TESS (2 actors, licence conflict), JL-Corpus,
   EMOVO, AESDD (licence unverified), CASIA, CHEAVD (rights),
   EmoVoxCeleb (silver labels) — revisit only if licence text is
   obtained and a specific need is named.

Storage/handling for all: harness host only, never committed;
per-corpus licence file saved alongside data; certification splits
frozen and hashed before first run; each corpus gets a consumption
log (which actors/clips have been seen by which decision), because
CREMA-D's lesson is that held-out data is a non-renewable resource.

## Blockers / open questions

- MEAD Terms text + sentence language + subset download: unverified.
- JTES distributor/licence: unverified — the single biggest upside
  (100 Japanese speakers) if it clears.
- ESD licence: unverified (Chinese audio, 10+10 speakers, no FEA/DIS).
- EmoDB CC0: confirm on Zenodo record at download.
- TESS licence conflict: moot unless a smoke-test need appears.
- No licence-clean AV corpus >=30 actors exists in this survey;
  AV certification numbers will carry NC-aggregate-only status
  until T2 data exists. Weights must never train on NC/agreement
  corpora under the current Apache-2.0 shipping plan.
