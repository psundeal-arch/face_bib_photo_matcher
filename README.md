# face_bib_photo_matcher

Utility scripts for working with Google Photos shared albums and face indexing.

## Config File

Path: `config.yaml` (repo root).

Both downloader and website read this YAML by default.

- Downloader override: `--config /path/to/config.yaml`
- Website override: `APP_CONFIG_PATH=/path/to/config.yaml`
- Environment variables and CLI flags still override config values.

## Tests

Run unit tests:

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -q
```

Run integration tests (uses `tests/fixtures/BE7I4001.JPG` and real InsightFace runtime):

```bash
RUN_INTEGRATION_TESTS=1 python3 -m unittest discover -s tests -p 'test_*.py' -q
```

## Website (Bib + Face Match)

Path: `src/website`

This web app lets a user:
- take a photo from camera or upload one
- input a bib number
- tune embedding threshold (L2 distance, lower = stricter)
- run InsightFace to get face hash + embedding from the uploaded photo
- search matching entries from JSON files under `reports/*.json` using bib match and face similarity (exact face-hash match and embedding distance)

### Run

```bash
pip install flask opencv-python-headless insightface onnxruntime numpy pyyaml
python3 src/website/app.py --host 127.0.0.1 --port 8000
```

Open cover page: `http://127.0.0.1:8000`  
Input page: `http://127.0.0.1:8000/input`

### Run with Uvicorn (ASGI process manager)

```bash
pip install uvicorn asgiref
uvicorn --app-dir src/website asgi:app --host 127.0.0.1 --port 8000 --workers 1
```

### Deploy to a Linux server

Files added under `deploy/`:

- `deploy/deploy.sh`: sync repo to server, create virtualenv, install Python deps, install `systemd` unit, restart service
- `deploy/install_server.sh`: headless Linux install path that avoids GUI OpenCV system-library issues
- `deploy/face-bib-photo-matcher.service`: `systemd` unit for Uvicorn
- `deploy/nginx-face-bib-photo-matcher.conf`: reverse proxy config for `nginx`

Default assumptions:

- remote host: `69.48.203.86`
- remote user: `paulsun`
- app dir: `/home/paulsun/face_bib_photo_matcher`
- service name: `face-bib-photo-matcher`

Run:

```bash
chmod +x deploy/deploy.sh
./deploy/deploy.sh
```

Override defaults if needed:

```bash
REMOTE_USER=ubuntu REMOTE_APP_DIR=/srv/face_bib_photo_matcher ./deploy/deploy.sh
```

After the app service is healthy, install the `nginx` site on the server:

```bash
install -D -m 0644 deploy/nginx-face-bib-photo-matcher.conf /etc/nginx/sites-available/face-bib-photo-matcher.conf
ln -sf /etc/nginx/sites-available/face-bib-photo-matcher.conf /etc/nginx/sites-enabled/face-bib-photo-matcher.conf
nginx -t && systemctl reload nginx
```

If you do not have working `sudo`, a fallback is to run the app directly as `paulsun` and add a user crontab entry:

```bash
chmod +x deploy/start_server.sh
nohup ./deploy/start_server.sh >/dev/null 2>&1 &
(crontab -l 2>/dev/null; echo '@reboot cd /home/paulsun/face_bib_photo_matcher && ./deploy/start_server.sh') | crontab -
```

### Optional environment variables

- `APP_CONFIG_PATH`: YAML config path for website defaults (default: `<repo>/config.yaml`)
- `WEBSITE_REPORTS_DIR`: override report directory (default: `<repo>/reports`)
- `WEBSITE_RACE_REPORTS_JSON`: race->reports mapping JSON for dropdown, for example:
  - `{"2026 Boston Marathon":"reports","2026 Tokyo Marathon":"reports_tokyo"}`
- `WEBSITE_DEFAULT_RACE`: default selected race label in the dropdown
- `website.race_cover_images` in `config.yaml`: optional race->cover image mapping for home cover cards
  - put files under `src/website/static/images/`
  - map each race label to a filename, for example `"2026 Boston Marathon": "2026-boston-marathon.jpg"`
- `WEBSITE_INSIGHTFACE_DET_SIZE`: detector size (default: `640`)
- `WEBSITE_MAX_RESULTS`: max matches returned (default: `30`)
- `WEBSITE_DEFAULT_EMBEDDING_THRESHOLD`: default embedding L2 threshold if UI value is empty (default: `1.0`)

## Shared Album Face + Bib Pipeline

Script: `src/shared_album_downloader.py`

Downloads one or more public Google Photos shared albums, scans images with InsightFace and OCR, and writes one JSON report per album.

### Install dependencies

```bash
pip install opencv-python-headless insightface onnxruntime rapidocr-onnxruntime pillow pillow-heif numpy
```

Notes:
- HEIC/HEIF scanning is supported when `pillow-heif` is installed.
- If HEIC decode still fails in your environment, convert files to JPG/PNG as a fallback.

Playwright is REQUIRED for album discovery (static HTML extraction misses lazy-loaded
photos in large albums — an album can silently lose most of its photos without it).
The pipeline refuses to start when Playwright/Chromium is missing, unless
`--disable-dynamic-fetch` is passed explicitly:

```bash
pip install playwright
python3 -m playwright install chromium
```

### Command (multiple albums)

```bash
python3 src/shared_album_downloader.py \
  "https://photos.google.com/share/ALBUM_URL_1" \
  "https://photos.google.com/share/ALBUM_URL_2"
```

### Useful options

- `--config <path>`: YAML config path (default: `<repo>/config.yaml`)
- `-o, --output <dir>`: root folder for temporary downloaded media (default: `downloads`)
- `--output-json-dir <dir>`: output folder for per-album JSON files (default: `reports`)
- `--limit <n>`: max files to download per album
- `--workers <n>`: number of scan consumers (default: `2`, max: `6`)
- `--max-pending-downloads <n>`: cap of downloaded-but-not-yet-processed files; downloader pauses when cap is reached (default: `workers * 4`)
- `--checkpoint-batch <n>`: update album JSON after every N completed scans (default: `20`)
- `--delay <sec>`: delay between downloads
- `--insightface-det-size <n>`: detector input size (default comes from `config.yaml`; fallback is `320`)
- `--insightface-model-name <name>`: InsightFace model pack (default: `buffalo_l`; try `buffalo_s` for lower CPU)
- `--insightface-provider <auto|cpu|coreml>`: execution provider mode (default: `auto`; use `cpu` for lowest resource)
- `--face-distance-threshold <f>`: face-id grouping threshold (default: `1.0`)
- `--disable-bib-ocr`: disable bib OCR
- `--ocr-min-score <f>`: minimum OCR confidence score (default: `0.45`)
- `--ocr-variants <csv>`: OCR preprocess variants (default: `otsu`)
- `--ocr-disable-global-pass`: skip extra full-image OCR pass for speed
- `--disable-dynamic-fetch`: disable Playwright lazy-load scrolling and only parse initial HTML (can miss photos in large albums)

Low-CPU example:

```bash
python3 src/shared_album_downloader.py "<ALBUM_URL>" \
  --workers 1 \
  --insightface-provider cpu \
  --insightface-model-name buffalo_s \
  --insightface-det-size 320
```

### Behavior

- Producer/consumer pipeline:
  - producer downloads media and enqueues scan tasks
  - consumers scan images in parallel (InsightFace + OCR)
- URL discovery:
  - if Playwright is installed, the script auto-scrolls shared album pages to collect lazy-loaded media URLs
  - if Playwright is not installed, it falls back to static HTML extraction
- Cleanup:
  - each image is deleted right after scan completes
- Media handling:
  - non-image media (for example videos) are skipped from scanning and deleted
- Outputs:
  - one JSON file per album, named like `{album_slug}--{short_hash}.json`
- Resume behavior:
  - if an album JSON already exists, photos already listed in that JSON are skipped for both download and scanning
- Photo discovery behavior:
  - every run performs fresh album URL discovery before download/scan
- Report initialization:
  - after URL discovery, the report JSON is written immediately with `photo_list.all_urls` and `photo_list.selected_urls` before scanning starts

### Per-album JSON content

Each JSON contains:

- `album`: album metadata and counts
- `download`: downloaded files, failures, skipped non-images, status
- `settings`: run settings
- `summary`: image/face totals
- `cleanup`: deleted file counts and delete errors
- `face_index`: grouped face hashes
- `images`: per-image face and bib OCR results
  - each face now includes `embedding` (InsightFace vector) so cross-photo person matching can run from report JSON alone

## Backups

The site reads `index.db` and `embeddings.f32` and nothing else. The scan
reports can rebuild the photos and the faces, but not the person ids people
have bookmarked, and not the manual corrections.

```bash
./backup_index.sh                 # snapshot under backups/, keeps 7
./backup_index.sh /mnt/elsewhere  # and a copy off this disk
```

`sqlite3`'s own `.backup` is used instead of `cp`, because the database is
live: a copied file can land mid-transaction, and with WAL the newest data
may not be in the file at all. The vector file is append-only, so rsync
sends only the new tail; one copy is kept rather than one per run, since it
is 336 MB and the old bytes never change.

A snapshot takes under a second here (88 MB database, 171,904 faces) and has
been restored and served from -- the gallery renders 1,616 people out of it.
A backup nobody has restored is not a backup.

Daily, on the server:

```
15 3 * * * cd /home/paulsun/face_bib_photo_matcher && ./backup_index.sh >> backups/backup.log 2>&1
```

## Measuring the matching

```bash
python src/eval_match.py --event "Redmond Harvest Half 2026" --out eval/before.json
# change something
python src/eval_match.py --event "Redmond Harvest Half 2026" --out eval/after.json
```

The answer key is the numbers already in the database: two faces wearing the
same number are the same runner. No one has to label anything, and the set
can be rebuilt whenever the index changes.

Read the scores as a comparison, never as a grade:

- **Only within one event, with the same settings on both sides.** Boston
  scores P@20 0.44 against its own numbers and 0.60 once the key is filtered
  to numbers read often and confidently (`--min-support 5 --min-confidence
  0.8`), because most of that gap was noise in the key. The same filter
  leaves 555 usable numbers in Boston and 7 in Redmond -- confidence means
  different things in albums scanned in different eras.
- **An event that reads no numbers is refused, not scored.** A picnic has no
  free ground truth; judging it means looking at crops, carefully.
- **Precision is a lower bound.** A number read can be wrong, and a runner
  whose number was never read counts as neither right nor wrong.

Baseline at the time of writing, 150 queries each, threshold 1.0:

| Event | P@20 | Recall | Right at rank 1 | Never found |
| --- | --- | --- | --- | --- |
| Redmond Harvest Half 2026 | 0.62 | 0.66 | 71% | 20% |
| 2026 SU Mother's Day 5k | 0.71 | 0.74 | 79% | 13% |
| 2026 8hr Relay | 0.73 | 0.43 | 77% | 12% |
| 2026 Boston Marathon | 0.44 | 0.44 | 44% | 45% |

Raising the query threshold from 0.8 to 1.2 on Redmond buys recall 0.50 ->
0.73 and costs precision 0.653 -> 0.638; on Boston the same move collapses
precision to 0.17 for almost no recall. Thresholds are per event, and this
is how to pick one.

## Google Drive Source

Scripts: `src/drive_source.py`, decoding in `src/image_io.py`

Drive is a better discovery path than a Google Photos shared album — a real API
with paging, rather than driving a browser — but it cannot be used as an image
host, so every byte goes through this server.

```bash
# list a folder into the URL list the scanner already reads
python src/drive_source.py list "https://drive.google.com/drive/folders/<id>" \
  reports_2027_su_5k/su5k-2027.urls.json --album-title "2027 SU 5k" [--recursive]

# then scan it like any other album
EVENT_LABEL="2027 SU 5k" ./scan_album.sh reports_2027_su_5k/su5k-2027.urls.json

python src/drive_source.py check --folder "<folder url or id>"   # credentials first
```

The URL list carries each file's real name alongside its id, so photos keep
their names instead of being called after an opaque id.

### Credentials

They live outside the repo, in `~/.config/face_bib/`, mode 600, and
`config.yaml`'s `drive:` section points at them. Three ways, simplest first:

1. **An API key**, for a folder shared with *anyone with the link*. No
   account, no token, nothing to refresh: Drive answers `files.list` and
   `files.get?alt=media` for a public folder with `key=` alone. Restrict the
   key to the Drive API when you create it. `config.yaml` is committed, so the
   key goes in the `DRIVE_API_KEY` environment variable or in the file
   `drive.api_key_file` points at — not inline.
2. **Service account key** (`drive.service_account_file`). No interactive
   consent, which is the point — the server has no way to give any. Create the
   key in Google Cloud, then either share the photo folder with the service
   account's own address (works for a personal Google account), or, in a
   Workspace domain, have an admin grant that service account's client ID the
   `drive.readonly` scope and set `drive.subject` to a user in the domain.
   With that **domain-wide delegation** the service account sees everything
   that user sees and no folder needs sharing at all. This box has no GCP
   metadata service, so the key file is what signs the token.
3. **A saved user token** (`drive.oauth_token_file`, an `authorized_user`
   JSON). The fallback when there is no service account to use.

Only `drive.readonly` is requested. A private folder needs option 2 or 3; an
API key can only read what is already public.

### Why the server serves the images

| What Drive offers | Why it is unusable |
| --- | --- |
| `uc?export=view` | Stopped serving images in January 2024 |
| `thumbnailLink` | Signed URL, expires in about an hour, not to be cached |
| `thumbnail?sz=` | Caps near 1600px and gets rate limited |
| Files over 100 MB | Answer with a virus-scan interstitial |

So `photo_preview_url` and `photo_download_url` return this site's own
`/photo?id=<file_id>` for Drive photos, and the server fetches and caches the
bytes. That route only answers for file ids it can find in the index database —
it is not a URL proxy.

### Downsampling and orientation

Drive has no server-side resizing: `files.get?alt=media` returns the original,
which from a DSLR is 24 megapixels. Every image now enters through
`image_io.decode_image_bgr`, which applies the EXIF orientation tag, reads HEIC
(common for phone photos in Drive), refuses absurd pixel counts, and caps the
long side at 2400 before anything looks at the array. Running whole-frame OCR
over full-size originals is what once took a scan to 13 GB and an OOM kill.

That decoder replaced three different paths that disagreed. The one that
matters in practice is HEIC: a real `.heic` in the test folder decodes to 7
faces here, while `cv2.imdecode` returns nothing at all for it. Orientation is
read here rather than left to OpenCV, whose handling of the tag has varied by
version — on the 5.0.0 installed here `imdecode` does apply it, so this part
costs nothing and stops depending on that. On the fixture image both decoders
produce the same 23 faces with the same hashes, so existing scans are
unaffected.

### When a file disappears

A deleted or unshared file answers 404 or 403. That is recorded against the
photo (`status = 'unavailable'`, `photo.unavailable_at`) and the scan carries
on — one pulled file cannot end an album. This is the same failure that took
out the 8hr Relay gallery when its shared album was withdrawn, which until now
could only be handled by editing `config.yaml` by hand.

## Index Database

Scripts: `src/index_db.py`, `src/vector_store.py`, schema in `src/schema.sql`

The scan reports are the archive; the queryable copy lives in SQLite (`index.db`)
with the embeddings beside it in a flat float32 file (`embeddings.f32`). The
reports had become both at once: 44,727 photos / 184,553 faces is 2.3 GB of JSON
that the website parsed and held in memory, growing by about that much a season.

```bash
# import scan reports (idempotent: re-run after a re-scan, only new rows land)
python src/index_db.py ingest reports_2026_8hr_relay --event-label "2026 8hr Relay"

# one event shot at several locations: same label, one directory at a time
python src/index_db.py ingest reports_redmond_startline --event-label "Redmond Harvest Half 2026"

python src/index_db.py events                      # what the database holds
python src/index_db.py verify reports_*/           # counts against the JSON
python src/index_db.py export <dir>/<album>.json out.json   # back to report format
```

On the server run the import the way scans run — a 341 MB report parses to a
couple of GB of Python objects, and the box serves other people's applications:
`sudo -n systemd-run --scope -p MemoryMax=7G --uid=paulsun nice -n 15 ...`

### Scanning writes into it directly

`scan_album.sh` (and `scan_url_list.py` under it) commits each batch of results
to the database and writes the report JSON once at the end, for the people index
and the archive:

```bash
EVENT_LABEL="Redmond Harvest Half 2026" ./scan_album.sh reports_redmond_startline/redmond-startline.urls.json 3
```

`EVENT_LABEL` must match the label in `config.yaml`'s `race_reports`; several
albums of one race share it on purpose. Without it the album title from the URL
list is used, which is right only for a one-album race.

Resuming is `SELECT source_url FROM photo WHERE album_id = ?`, so re-running the
same command picks up where a killed scan stopped. Photos that failed to
download are recorded too and not retried — pass `--retry-errors` for those.
Bib OCR follows `event.bib_ocr_enabled` unless `--bib-ocr` / `--no-bib-ocr`
overrides it for one run.

`album.scan_state` is `scanning` while a scan runs, `ready` when it finishes and
`failed` if it died, so a half-written album is distinguishable from a finished
one.

The Playwright album downloader (`shared_album_downloader.py`) still writes only
JSON. It is the URL-discovery path for Google Photos albums; scanning has run
through `scan_url_list.py` since the queue scripts were written, so its own scan
loop is not on the live path.

### What lives where

| | |
| --- | --- |
| `index.db` | photos, faces, bib readings, events, people, organizations (80 MB for 171,696 faces) |
| `embeddings.f32` | raw float32, one L2-normalized 512-d row per face, append-only (336 MB) |
| `embeddings.f32.meta.json` | row count, dimension, and which model produced them |

Embeddings stay out of the database because they are 99% of the data and every
query does the same thing to all of them. `numpy` over a memmap searches 171,696
faces in 10.5 ms, and a single event — whose rows are one contiguous block, see
`album.emb_row_start` — in 0.1 ms. No ANN index is needed at this scale; float16
and int8 both measured *slower* (no BLAS path, or a conversion back).

**Row numbers are permanent.** `face.emb_row` points into that file, so rows are
only ever appended, never moved. The scanner writes vectors and fsyncs *before*
committing the rows that reference them, so an interrupted run can leave an
orphan tail — `verify` reports it, `VectorStore.truncate()` removes it.

Faces are stored unfiltered, with their `det_score`: callers filter in their
WHERE clause. A face that was never written can never be found again, so the
index is wide and the queries are strict.

## People Gallery (Person Index)

Script: `src/build_person_index.py`

Clusters the faces in one or more reports into people, and writes a `*.persons.json`
sidecar the website reads. `--merge-out` clusters several albums together so a runner
photographed at different locations is one person instead of one per album.

```bash
# one album
python src/build_person_index.py <reports_dir>/ --face-crops --provider cpu

# every location of a race as a single gallery
python src/build_person_index.py reports_a/ reports_b/ \
  --merge-out reports_all/merged.persons.json --face-crops --provider cpu
```

Then warm the crop cache, or the first visitor waits while the server fetches every
source photo: `python src/warm_face_crops.py "<race label>" --workers 6`.

### Clustering parameters

| Flag | Default | Why |
| --- | --- | --- |
| `--min-face-px` | 40 | Faces narrower than this carry no usable identity — the embedding washes out and sits close to every other blurred face. Admitting them merged unrelated runners into one 1257-photo "person" (median face width 29px). 40px is the floor where clusters still hold; 30px collapses into a 634-photo blend. |
| `--cosine-min` | 0.65 | Below ~0.60 the embeddings chain distinct people together. Chosen by measuring bib-read purity per cluster: it plateaus at 0.65 while higher values mainly split one person across several clusters. |
| `--min-samples` | 3 | DBSCAN core-point rule. The merged Redmond gallery uses 2 to keep sparse people. |
| `--no-bib-merge` | bib merging on | By default two clusters are rejoined when they voted the same bib **and** their faces still match at 0.45 — enough to reunite a runner shot from the front and the side, without fusing different people when a number is misread. Pass the flag to turn that off. |

Raising `--min-face-px` costs coverage unevenly: locations shot from a distance lose
almost everything. NE 85th St Bridge (median face 31px) keeps 2345 photos at 40px but
only 100 at 60px.

### Checking whether a cluster is really one person

Crop each member at the **bbox stored in the report**. Re-detecting and taking the
highest-scoring face shows a bystander in group photos, which makes clean clusters look
blended — that mistake produced two wrong conclusions before it was caught.

## Federated search (prototype)

Scripts: `src/federated_search.py`, `src/federation.py`, `src/local_backend.py`, `src/findme_backend.py`

This project is one face-recognition system holding some events. Others exist,
each with its own events, model and matching rule. A *backend* is one such
system; a federated search asks every backend about the events it holds and
returns the answers grouped by event. Scores are never compared across
backends -- ours is an L2 distance, FindMe's a T-normalised fusion -- so each
system decides what matches by its own rule and reports `confident` or
`possible`.

Backends are listed in `config.yaml` under `federation.backends`:

| kind | what it is | selfie leaves this machine |
| --- | --- | --- |
| `local` | this project's `index.db`, through the same `gallery_db.match_in_event` the website uses | no |
| `findme` | a deployment of [admin-mmr/event-photo-database](https://github.com/admin-mmr/event-photo-database) | yes, needs `--consent` |

```bash
python src/federated_search.py backends          # what is configured, and whether it answers
python src/federated_search.py events            # every event, per backend, with what it can be searched by

python src/federated_search.py search me.jpg --event "NYC Marathon" --name "Your Name" --consent
python src/federated_search.py search me.jpg --bib 1234 --all-events --name "Your Name" --consent \
    --download found/ --json found/results.json
```

A search names its events (`--event`, repeatable: an id, `backend:id`, or part
of a name) or says `--all-events`. `--possible` adds each backend's near-misses.
One backend failing, or one event, does not cost the others their results.

### FindMe

FindMe has no key a server can search with: every call needs the ID token of a
user signed in to *that* deployment. This backend therefore acts as one person
-- whoever owns the refresh token below -- and FindMe records the consent, each
search and the selfie under that account. **That makes this a single-user
prototype.** Searching other people's selfies through it would file their
biometrics under your name; opening it to others needs each user's own sign-in
(FindMe's admins must authorize this site's domain) or a partner-level key from
its maintainers.

Credentials stay outside the repo:

```bash
mkdir -p ~/.config/face_bib && chmod 700 ~/.config/face_bib
# ~/.config/face_bib/findme.json: {"api_key": "...", "refresh_token": "..."}
chmod 600 ~/.config/face_bib/findme.json
```

Both values are in the browser where you are signed in to the FindMe site, in
the Firebase web SDK's usual place: DevTools -> Application -> IndexedDB ->
`firebaseLocalStorageDb` -> the `firebase:authUser:...` entry -> `apiKey` and
`stsTokenManager.refreshToken`. The refresh token is as good as the account's
password for that service: the file is refused if other users can read it, and
the token is only ever sent to Google's sign-in endpoint.

What a FindMe search does:

- The selfie is uploaded once, with the first event; FindMe stores it, and the
  remaining events reuse it by id. Several selfies are sent together every
  time instead, because FindMe stores only the first.
- When the search ends the stored selfie is deleted, unless `--keep-reference`.
  Only an upload this run can show it created is deleted; anything already
  under My Data there is left alone.
- Photo links in the results are signed and expire. `--download` saves each
  event's photos as soon as that event answers.
- FindMe allows 20 searches a minute per account. Events are searched one after
  another, a short limit is waited out once, and a long one ends that backend
  with the remaining events reported as skipped.
- There is no bib search there. `--bib` applies to backends that read numbers.

The backend is unit-tested against a stand-in for FindMe's API
(`tests/test_findme_backend.py`); see `FINDME_RESEARCH.md` for what was observed
on the live deployment.

## Scan Config Benchmark

Script: `src/benchmark_face_scanner.py`

Compare scan duration across different InsightFace config combinations on the same input image set.

### Parallelism sweep

`--parallel-sweep` runs the real thing — several worker threads, each with its
own models — over a directory of already-downloaded images, and reports
photos/minute and peak memory instead of per-image latency:

```bash
python3 src/benchmark_face_scanner.py /tmp/bench_images \
  --parallel-sweep "1x1,3,3x2,4x2" --config "prod|cpu|buffalo_l|640|true"
```

`workers x threads`; a bare number leaves onnxruntime at its default of one
thread per core. Measured on the 8-vCPU server over 30 Redmond photos at the
`det_size` the scanner actually uses, 640 — the same 149 faces a real scan of
those photos finds:

| workers × threads | with bib OCR | without bib OCR | peak RSS (OCR on) |
| --- | --- | --- | --- |
| 1 × 1 | 16.3/min | 49.7/min | 965 MB |
| 3 × default (8) | 21.9/min | 109.0/min | 2,404 MB |
| **3 × 2** | **22.7/min** | **153.3/min** | 3,042 MB |
| 4 × 2 | 21.0/min | 151.3/min | 3,779 MB |

Three workers at two threads each is best in both modes, and `scan_album.sh`
passes it. The box has 8 vCPUs and onnxruntime defaults to one thread per core,
so three workers were asking for 24 between them: fixing that is worth 41% on
the no-OCR path and 4% with OCR. A fourth worker costs 700 MB and returns
nothing.

**Bib OCR is the whole cost**: 6.8× slower, and it barely parallelizes — one
worker to three buys 39% with OCR against 3.1× without — because RapidOCR does
its work in Python and holds the GIL. A photo with ten faces runs eleven OCR
passes, one per torso crop plus the whole frame, against one detection pass.
Turning OCR off for an event with no numbers (`event.bib_ocr_enabled`) is worth
more than any threading change.

Downloading is not the bottleneck: the same 30 photos scanned end to end,
fetched over the network, took 76 s against 79 s for the local files, so the
three workers already hide the network behind each other's compute. A
prefetch queue would buy nothing.

To make OCR races faster the lever is processes, not threads (the GIL is the
wall) — or less OCR work, e.g. skipping torso crops for faces too small to
carry a readable number. Neither is worth doing before there is a way to
measure what it costs in recall.

### Quick example

```bash
python3 src/benchmark_face_scanner.py tests/fixtures/BE7I4001.JPG \
  --repeat 3 \
  --warmup 1 \
  --config "cpu-l-640|cpu|buffalo_l|640|false" \
  --config "cpu-l-320|cpu|buffalo_l|320|false" \
  --config "coreml-l-320|coreml|buffalo_l|320|false" \
  --csv-out reports/scan_benchmark.csv
```

Config format:

- `label|provider|model|det_size|bib_ocr`
- example: `cpu-s-320-noocr|cpu|buffalo_s|320|false`

If `--config` is not provided, the script runs built-in default comparison configs.

OCR tuning env vars (used by scanner + benchmark):

- `OCR_MIN_SCORE` (default: `0.45`)
- `OCR_VARIANTS` (default: `otsu`)
- `OCR_ENABLE_GLOBAL_PASS` (default: `1`)

## InsightFace Hash Registry Usage

Script: `src/insightface_hashcode.py`

This script takes a person's `name` and a `photo_path`, runs InsightFace, and upserts the result into a JSON file that can store many people.

### Install dependencies

```bash
pip install opencv-python-headless insightface onnxruntime numpy
```

### Command

```bash
python3 src/insightface_hashcode.py "Alice" /path/to/alice.jpg
```

### Useful options

- `--db <path>`: JSON registry path (default: `people_face_hashes.json`)
- `--all-faces`: store hashcodes for all faces detected in the photo (default stores largest face only)
- `--det-size <int>`: InsightFace detector size (default: `640`)

Examples:

```bash
python3 src/insightface_hashcode.py "Bob" /data/bob.jpg --db data/people.json
python3 src/insightface_hashcode.py "Carol" /data/team_photo.jpg --all-faces
```

### JSON format

The registry file has this structure:

```json
{
  "version": 1,
  "people": [
    {
      "name": "Alice",
      "samples": [
        {
          "photo_path": "/abs/path/to/alice.jpg",
          "added_at": "2026-04-23T16:00:00+00:00",
          "face_count": 1,
          "hashcodes": ["..."],
          "faces": [
            {
              "face_index": 1,
              "hashcode": "...",
              "embedding": [0.123456, -0.234567, 0.345678],
              "det_score": 0.99,
              "area": 16800.0
            }
          ]
        }
      ]
    }
  ]
}
```

Behavior:

- If `name` does not exist, a new person entry is created.
- If the same absolute `photo_path` already exists under that person, the sample is updated.
- Otherwise, a new sample is appended under that person.
