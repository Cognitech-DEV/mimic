# T1 corpus download ledger

Date: 2026-12-26 (JST). Kiji-approved acquisition round following
`t1-corpus-survey.md`. Scope executed exactly as gated: licence
verified on the official record before each download; anything that
failed its gate was not downloaded. No model was run on any new
corpus; inventory only (file counts, CSV/filename parsing, WAV
header/duration scan, checksums). Raw data lives only on the harness
host (pop-os `~/mimic-harness/t1-corpora/`), never in git.

Download route: pop-os direct to Zenodo was tried first and worked
but aggregated only ~0.55 MB/s (single- and 6-connection), and the
SSH session dropped mid-transfer; partial files on pop-os were
deleted. Files were then downloaded to the dev VM staging area
(`~/workspace/mimic-harness/t1-staging/`, 8-way parallel range
requests), md5-verified against the Zenodo-published checksums,
inventoried, and rsynced to pop-os; sha256 re-verified on pop-os
after sync (see per-corpus entries).

## Reconciliation summary (survey claim vs measured)

| Corpus | Gate / licence verified | Downloaded | Clips claim -> measured | People claim -> measured | Size claim -> measured |
|---|---|---|---|---|---|
| Emozionalmente | CC BY 4.0 on Zenodo 12616095 v1.1 + OpenSLR SLR161: **pass** | yes, `emozionalmente.zip` | 6,902 -> **6,902 WAV** | 431 -> **431 actors** | ~0.58 GB unverified -> **558,910,248 B zip** |
| EmoDB | CC0-1.0 expected; Zenodo 7447302 v1.3.0 record says **CC BY 4.0**: **gate fail** | **no** | 535 (not measured) | 10 (not measured) | 40.0 MB on record (39,981,818 B, not downloaded) |
| CaFE | CC BY-NC-SA 4.0 on Zenodo 1219621 v1.0 + in-archive License.txt: **pass** | yes, 48 kHz only, `CaFE_48k.zip` | 936 -> **936 WAV** | 12 -> **12 actors** | unverified -> **190,520,647 B zip** (192 kHz parts 1,215,441,133 + 887,490,047 B not taken) |
| OGVC | research-only, NII SRC application | no (application only, see below) | 9,114 + 2,656 (official page) | 13 + 4 (official page) | 2 DVD, no fee |
| MEAD / JTES / ESD / SAVEE | per survey | no | - | - | status only, see below |

Measured discrepancies vs survey/record claims, explicitly:

1. **EmoDB licence is CC BY 4.0 on the official Zenodo record, not
   CC0-1.0** (survey had CC0 via audb, flagged for re-confirmation).
   The latest version of the record also shows CC BY 4.0. Per the
   strict gate for this round it was **not downloaded**. CC BY 4.0 is
   still licence-clean for certification/repo aggregates/weights with
   attribution, so this is a re-approval item, not a blocker in
   substance: approve download under CC BY 4.0 and it can be fetched
   as-is (record file `emodb.zip`, 39,981,818 B,
   md5 `9d21362dbc5676ef3ab4745d83ced0db` per record).
2. **Emozionalmente mean clip duration measured 3.289 s**
   (median 3.168, SD 1.025, min 0.755, max 13.874, total 22,698 s),
   vs 3.81 s claimed on the record/OpenSLR page. Counts, actors,
   sentences and class balance all match claims exactly; only the
   duration statistic does not reproduce from the shipped WAVs.
3. **Emozionalmente clips/actor is highly skewed**: mean 16.0 but
   median 8, p25 3, p75 17, p90 42, max 105; 44 actors have 1 clip,
   170 have <=5, 41 have >=50. The survey's "m~16,
   clustering-friendly" assumption needs the skew, not the mean: in
   the official test partition one actor contributes 105 of 1,334
   clips (7.9%). Cluster-honest CI work must use the measured
   distribution.
4. **CaFE record 1219621 (v1.0) is marked obsolete on the record
   itself** ("This version 1.0 is now obsolete"). Latest version is
   v1.1, Zenodo record 1478765, same CC BY-NC-SA 4.0 licence,
   `CaFE_48k.zip` 187,220,691 B (md5
   `5153e8093056174d41bc0afbb4c11d64`). This round downloaded the
   specified record 1219621 v1.0; whether to re-fetch v1.1 (content
   differences unknown) is an open decision. No model has touched
   either version, so re-fetching costs nothing but bandwidth.
5. Survey estimate "~5,900 Emozionalmente clips after dropping
   SURPRISE" -> measured **5,916** (986 per class x 6). Survey
   "~800 CaFE after dropping SUR" -> measured **792** (neutral is
   half-size: 72 vs 144 per other class, because neutral has no
   intensity pair).

## Emozionalmente (Italian, audio) - downloaded

- Source: https://zenodo.org/records/12616095 (v1.1, DOI
  10.5281/zenodo.12616095), file
  `https://zenodo.org/api/records/12616095/files/emozionalmente.zip/content`;
  also OpenSLR SLR161 https://www.openslr.org/161/ (licence there:
  "Creative Commons Attribution 4.0 International", external URL
  points to the same Zenodo record). Record licence field:
  `cc-by-4.0`. Creator: Catania, Fabio. Citation: Catania, Wilke &
  Garzotto, IEEE TASLP 33:1142-1155, 2025,
  doi 10.1109/TASLPRO.2025.3540662.
- Licence points: CC BY 4.0 - use/redistribute/adapt incl.
  commercially, with credit + licence link + change indication.
  Repo aggregates and shipped weights permitted with attribution
  notice. Snapshot saved as `LICENSE-emozionalmente.txt` beside data.
- Landing: pop-os `~/mimic-harness/t1-corpora/emozionalmente/`
  (`emozionalmente.zip` + `extracted/` + licence + consumption log).
- Zip: 558,910,248 B; md5 `398c6502dd2b0e1e810f927c12897547`
  (matches Zenodo-published md5); sha256
  `6a1fed885668374e2802ae4cfd27c6cdf1db652b8856c6e91e74fe61add3d2b9`
  (verified in staging and again on pop-os after rsync).
- Extracted: 731,846,262 B apparent, 6,914 files (6,902 WAV, 6 CSV,
  README.txt, 5 `__MACOSX` resource-fork stubs).
- Measured inventory: 6,902 WAV, all readable, all 16 kHz / mono /
  16-bit. 431 distinct actors in `metadata/samples.csv`; 18 distinct
  sentences (356-406 clips each); emotions exactly balanced:
  anger/disgust/fear/joy/neutrality/sadness/surprise = 986 each.
  6-class subset (drop surprise): 5,916 clips. Evaluations CSV:
  34,510 rows, 829 distinct evaluators (5 per clip, as claimed).
  Duration: total 22,698.0 s, mean 3.289 s (claim 3.81 s, see
  discrepancy 2), median 3.168, SD 1.025, min 0.755, max 13.874.
  Clips/actor skew: see discrepancy 3.
- Official speaker-independent split (shipped, measured actor/file
  overlap between partitions = 0): train 4,366 clips / 274 actors,
  dev 1,202 / 69, test 1,334 / 88. Test per class: anger 199,
  disgust 197, fear 177, joy 192, neutrality 203, sadness 177,
  surprise 189; 6-class test = 1,145 clips. Split list hashes frozen
  in `consumption-log.md` beside the data before any model run
  (test sorted-file-list sha256
  `4d85d881f506783839530a0ae9044a7748895ff1b366b04a3f31c62b8021c545`;
  6-class test list
  `9e45eb9c198e7ec64632b535210d953ca08b8dc30da8d66e7ccae9a9196911c3`).
  Test = untouched certification; dev = pipeline debugging then
  declared consumed; train = training/calibration.

## EmoDB (German, audio) - NOT downloaded (licence gate)

- Source checked: https://zenodo.org/records/7447302 (v1.3.0, DOI
  10.5281/zenodo.7447302). Record licence field: `cc-by-4.0`, not
  CC0-1.0 as the survey's audb listing suggested. Latest version of
  the record also shows CC BY 4.0. Description claims (unmeasured):
  535 samples, 10 actors, 16 kHz, speaker split 6 train / 4 test.
  Record file: `emodb.zip` 39,981,818 B, md5
  `9d21362dbc5676ef3ab4745d83ced0db`.
- Gate for this round was "re-confirm CC0-1.0 on the record, else do
  not download". It did not re-confirm, so nothing was fetched and no
  directory was created. Next step: Kiji/coordinator approval to
  proceed under CC BY 4.0 (attribution required; otherwise same
  posture as Emozionalmente). Survey numbers for EmoDB remain
  unverified until then.

## CaFE (Canadian French, audio, NC) - downloaded, local-only

- Source: https://zenodo.org/records/1219621 (v1.0, DOI
  10.5281/zenodo.1219621), file `CaFE_48k.zip` via the record API.
  Record licence field: `cc-by-nc-sa-4.0`; description and in-archive
  `License.txt`/`Readme.txt` state CC BY-NC-SA 4.0 explicitly.
  Creators: Gournay, Philippe; Lahaie, Olivier; Lefebvre, Roch.
  192 kHz parts (1,215,441,133 + 887,490,047 B) not downloaded; the
  48 kHz version was taken per plan. v1.0-obsolete / v1.1 note: see
  discrepancy 4.
- Licence points: CC BY-NC-SA 4.0 - non-commercial only, attribution,
  ShareAlike for adaptations. Handling: local certification +
  aggregate metrics only, never shipped weights, never committed.
  Snapshot saved as `LICENSE-cafe.txt` beside data.
- Landing: pop-os `~/mimic-harness/t1-corpora/cafe-nc/` (`-nc`
  suffix marks NC local-only; zip + `extracted/` + licence +
  consumption log).
- Zip: 190,520,647 B; md5 `6db36ad06e5265eb1842d81de29bb610`
  (matches Zenodo-published md5); sha256
  `334b6667345954e28c66db92efc2f2e4a4b8ccf37c0fc4a6fb26c4d3a07a25eb`
  (verified in staging and again on pop-os after rsync).
- Extracted: 399,104,772 B apparent, 938 files (936 WAV +
  License.txt + Readme.txt).
- Measured inventory: 936 WAV, all readable, all 48 kHz / mono /
  16-bit. 12 actors x 78 clips each (odd = male, even = female per
  Readme); 6 sentences x 156. Emotion counts: anger (Colere) 144,
  disgust (Degout) 144, joy (Joie) 144, fear (Peur) 144, sadness
  (Tristesse) 144, surprise 144, neutral (Neutre) 72. Intensity:
  low (Faible) 504 incl. all 72 neutral, high (Fort) 432.
  6-class subset (drop surprise): 792 clips. Duration: total
  4,155.7 s, mean 4.440 s, median 4.409, SD 0.797, min 2.557,
  max 7.745.
- No official split ships with the corpus. Consumption log template
  created beside the data; certification partition must be defined
  actor-disjoint and hash-frozen before any model run. Nothing
  frozen yet, nothing consumed.

## OGVC (Japanese, audio) - application record only, not downloaded

Official page checked 2026-12-26:
http://research.nii.ac.jp/src/en/OGVC.html (DOI
10.32130/src.OGVC). Natural speech 9,114 utterances / 13 speakers
(9M/4F), acted 2,656 / 4 professional actors (2M/2F); WAV 48 kHz
natural, 44.1 kHz acted; distribution 2 DVD; research purpose only;
no fee; all documents in Japanese.

Application route (NII Speech Resources Consortium,
http://research.nii.ac.jp/src/en/register.html and FAQ
http://research.nii.ac.jp/src/en/faq.html):

1. Email the SRC secretariat (address on the register page,
   `src` at `nii.ac.jp`) with: corpus requested (OGVC), applicant
   name, affiliation, title, email, postal address, telephone,
   and specific purpose of use.
2. Application is reviewed; availability is emailed back with a
   Letter of Pledge form for the corpus.
3. Sign the Letter of Pledge and return it by postal mail.
4. Corpus is sent after the signed form is confirmed; FAQ says free
   corpora ship about one week after an acceptable pledge is
   received.

Items needing Kiji's decision/signature before applying:

- **Eligibility**: the register page states "use is limited to
  non-commercial research purposes, primarily at a university or
  public research institution". Mimic/Cognitech is a company
  open-source project; whether that qualifies, and under what
  affiliation/purpose wording, must be settled by Kiji before the
  application email is sent. Do not misstate affiliation or purpose.
- Applicant name/title/affiliation and the purpose statement.
- Signing the Letter of Pledge (postal mail) once issued.
- Accepting research-only terms: local + aggregate reporting only,
  no shipped weights, no redistribution (per survey posture).

## Not downloaded this round (status only)

- **MEAD**: unchanged from survey - Terms of Use PDF still unread,
  access by approved request, NC research, front-view subset volume
  unverified. Do not download before Terms are read and access is
  approved.
- **JTES**: distributor/licence still unverified (survey). No
  download until terms are confirmed in writing.
- **ESD**: access on request, licence unverified, no FEA/DIS. No
  download.
- **SAVEE**: registration + own research licence, manual
  verification. Not registered this round; AV sanity tier only.

## Open decisions

1. EmoDB under CC BY 4.0 (not CC0): approve download?
2. CaFE v1.1 (record 1478765) vs downloaded v1.0: re-fetch?
3. OGVC eligibility/affiliation/purpose + pledge signature (Kiji).
4. Emozionalmente test-partition actor skew (one actor = 7.9% of
   test): certification protocol must state cluster handling
   (e.g. actor-capped subsample frozen before first run, or
   cluster-bootstrap CI) - decide at config-freeze time, before any
   model touches the test partition.
