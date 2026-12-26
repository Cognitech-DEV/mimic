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

1. ~~EmoDB under CC BY 4.0 (not CC0): approve download?~~
   **Closed 2026-12-26**: Kiji approved; downloaded in round 2
   below (Tier A).
2. ~~CaFE v1.1 (record 1478765) vs downloaded v1.0: re-fetch?~~
   **Closed 2026-12-26**: Kiji approved; v1.1 downloaded in round 2
   below (Tier B test-only), v1.0 removed after diff verification.
3. OGVC eligibility/affiliation/purpose + pledge signature (Kiji).
4. Emozionalmente test-partition actor skew (one actor = 7.9% of
   test): certification protocol must state cluster handling
   (e.g. actor-capped subsample frozen before first run, or
   cluster-bootstrap CI) - decide at config-freeze time, before any
   model touches the test partition.

## Round 2 - 2026-12-26 (Kiji-approved Tier A/B rule)

Kiji approved 2026-12-26: data with a licence issue is either
test-only or used under a permissive licence with attribution;
output ships MIT. Tier A = permissive + attribution, may train
shipped weights. Tier B = NC/SA/research-only, test-only. This
closed open decisions 1 (EmoDB under CC BY 4.0) and 2 (CaFE v1.1
re-fetch) above. Same route as round 1: licence/md5 re-verified on
the Zenodo record API before download, download + inventory in VM
staging (`~/workspace/mimic-harness/t1-staging/`), md5 verified
against the record, rsync to pop-os (remote rsync `nice -n 10
ionice -c 3`), sha256/md5 re-verified on pop-os. No model run;
inventory only. pop-os CI was busy throughout (4 Runner.Workers,
load1 17.15 at 13:45 JST, 8.25 with 3 Workers at 13:51); all
download/inventory work stayed on the VM, only the light rsync
touched pop-os. Runners untouched.

### EmoDB (German, audio) - downloaded, Tier A

- Source: https://zenodo.org/records/7447302 (v1.3.0, published
  2022-12-16, DOI 10.5281/zenodo.7447302, concept DOI
  10.5281/zenodo.7447301). Record licence field re-verified before
  download: `cc-by-4.0`. Creators (TU-Berlin): Felix Burkhardt
  (ORCID 0000-0002-2689-0545), Astrid Paeschke, Miriam Kienast,
  Walter F. Sendlmeier, Benjamin Weiss. Citation on record:
  F. Burkhardt, A. Paeschke, M. Rolfes, W. Sendlmeier, B. Weiss,
  "A Database of German Emotional Speech," Interspeech 2005.
  Funding note: DFG Grant no. SE 462/3-1. Attribution block for
  NOTICE is in `LICENSE-emodb.txt` beside the data (note: record
  creator "Miriam Kienast" vs archive db.yaml author "Miriam
  Rolfes"; record form used).
- **Licence discrepancy inside the archive**: bundled audformat
  `db.yaml` states `license: CC0-1.0`, `usage: unrestricted`,
  while the Zenodo distribution record states CC BY 4.0. Handling
  follows the stricter record licence (CC BY 4.0 + attribution);
  the CC0 claim is not relied on. This resolves discrepancy 1
  above in favour of the record, as gated.
- Landing: pop-os `~/mimic-harness/t1-corpora/emodb/`
  (`emodb.zip` + `extracted/` + `LICENSE-emodb.txt` +
  `consumption-log.md`), 87,706,954 B, 549 files.
- Zip: 39,981,818 B; md5 `9d21362dbc5676ef3ab4745d83ced0db`
  (matches record); sha256
  `1beeeee9276a43ab0c81fce3954ed7827afb677d2be5a336ac1ccac05e360155`
  (verified in staging and again on pop-os after rsync).
- Extracted: 47,720,736 B apparent, 546 files (535 WAV + db.yaml +
  5 CSV + 5 PKL audformat tables). Zip CRC test clean.
- Measured inventory vs claim: **535 clips / 10 actors - exact
  match** (5 female / 5 male, ages 21-35 per `db.speaker.csv`).
  All 535 WAV readable, all 16 kHz / mono / 16-bit. Emotions:
  anger 127, boredom 81, neutral 79, happiness 71, fear 69,
  sadness 62, disgust 46 (7th class is boredom, not surprise;
  6-class subset dropping boredom = 454). Clips/actor 35-71
  (speaker 12 fewest, 16 most). 10 sentences (a01/a02/a04/a05/a07,
  b01/b02/b03/b09/b10), 49-62 clips each. Filename emotion letter
  vs `db.emotion.csv`: 0 mismatches. Duration: total 1,487.1 s,
  mean 2.780 s, median 2.590, SD 1.027, min 1.226, max 8.978;
  CSV durations match WAV headers to <1e-9 s. No electro-
  glottogram files in this zip (record description mentions EGG
  was recorded; only WAV + audformat metadata ship).
- Shipped split (audformat, db.yaml calls it "unofficial
  speaker-independent"): train 304 clips / 6 speakers
  (3, 8, 9, 10, 11, 13), test 231 / 4 speakers (12, 14, 15, 16);
  actor and file overlap measured 0, union = 535. Split list
  hashes frozen in `consumption-log.md` beside the data before
  any model run (test sorted-file-list sha256
  `1ab102ef77c2359a3c73f66a42df0100ee0afcf3276f0348ec878f6c2f3bf2d2`;
  train
  `40089e444599d9d52b772a608a66ebadcbf13a3d29bb02275a8d33b636389dff`).
  Test = untouched certification; train = training/calibration.

### CaFE v1.1 (Canadian French, audio, NC) - downloaded, Tier B test-only; v1.0 removed

- Source: https://zenodo.org/records/1478765 (v1.1, DOI
  10.5281/zenodo.1478765, concept DOI 10.5281/zenodo.1219620).
  Record licence field re-verified before download:
  `cc-by-nc-sa-4.0`; description and in-archive License.txt state
  CC BY-NC-SA 4.0. Creators (Universite de Sherbrooke): Gournay,
  Philippe; Lahaie, Olivier; Lefebvre, Roch. 48 kHz file only;
  192 kHz parts on this record (1,179,032,091 + 847,633,304 B)
  not downloaded.
- Landing: pop-os `~/mimic-harness/t1-corpora/cafe-nc/` - v1.1
  **replaced** v1.0 as the canonical copy (zip + `extracted/` +
  `LICENSE-cafe.txt` + `consumption-log.md`), 586,502,871 B,
  942 files. Decision (this round): v1.0 deleted on pop-os and in
  VM staging after the diff below was verified - no model had
  touched either version, v1.0 is marked obsolete on its own
  record and its actor 11/12 labels are wrong (see diff), and it
  is re-fetchable from Zenodo record 1219621 (zip 190,520,647 B,
  md5 `6db36ad06e5265eb1842d81de29bb610`, sha256
  `334b6667345954e28c66db92efc2f2e4a4b8ccf37c0fc4a6fb26c4d3a07a25eb`,
  recorded in round 1 above and in `LICENSE-cafe.txt`). Keeping
  both would only risk accidental use of the obsolete labels.
- Zip: 187,220,691 B; md5 `5153e8093056174d41bc0afbb4c11d64`
  (matches record); sha256
  `8502b24986342ffc7533a2ae3047ee93952a1a6de9500250ae3388ac411d0529`
  (verified in staging and again on pop-os after rsync).
- Extracted: 399,277,650 B apparent, 939 files (936 WAV +
  License.txt + Readme.txt + Version-ChangeLog.txt). Zip CRC
  test clean.
- Measured inventory vs claim: **936 WAV / 12 actors - exact
  match**, identical structure to v1.0: 12 actors x 78 clips,
  6 sentences x 156, anger/disgust/joy/fear/sadness/surprise 144
  each + neutral 72, Faible 432 / Fort 432 / neutral 72.
  6-class subset (drop surprise): 792. All WAV readable, all
  48 kHz / mono / 16-bit. Duration: total 4,157.5 s, mean
  4.442 s, median 4.410, SD 0.799, min 2.557, max 7.745
  (v1.0 total was 4,155.7 s; delta is the one updated clip).
- **File-level diff v1.0 -> v1.1 (sha256 per extracted file)**:
  0 paths only in v1.0; 1 path only in v1.1
  (`Version-ChangeLog.txt`, new); 157 same-path files changed.
  Of those, 156 are exactly the actor 11 <-> 12 swap the
  changelog announces ("Swapped actor 11 and 12 according to
  Table"): every v1.1 `11-*` file is byte-identical to the v1.0
  `12-*` file of the same name and vice versa (156/156
  hash-verified). Per Readme, actor 11 is a 35-year-old man and
  actor 12 a 37-year-old woman, so **v1.0 gender attribution for
  actors 11/12 was reversed**; round-1 inventory counts are
  unaffected (they did not split by gender), but no v1.0
  actor-level label may be reused. The remaining changed file is
  `Dégoût/Fort/01-D-2-6.wav` (414,460 -> 587,174 B; sha256
  `e0742ca2...d64a2e` -> `b643587f...ac3aaa`), the changelog's
  "Updated 48kHz version of 01-D-2-6.wav". Content-hash multiset
  confirms: only the old 01-D-2-6 content left the corpus; only
  the new 01-D-2-6 and the changelog entered it. License.txt and
  Readme.txt are byte-identical between versions. This resolves
  discrepancy 4 above: v1.1 content differences are now known
  and confined to the swap + one clip.
- No official split ships; consumption log updated beside the
  data (v1.0 inventory + v1.1 inventory logged, split still not
  frozen). Certification partition must be defined
  actor-disjoint and hash-frozen before any model run. Tier B:
  test/certification only, never shipped weights.

### Open decisions after round 2

1. OGVC eligibility/affiliation/purpose + pledge signature
   (Kiji) - unchanged, see OGVC section above.
2. Emozionalmente test-partition actor skew cluster handling -
   unchanged, decide at config-freeze time.
3. CaFE certification split freeze (actor-disjoint, hash-frozen
   in its consumption log) before any model run - new explicit
   item, was implicit in the round-1 template.
