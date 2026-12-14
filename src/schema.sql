-- Relational index over scanned albums: photo -> face -> person -> event -> org.
--
-- The 512-float embeddings do NOT live here. They are 99% of the data (5,310
-- bytes as JSON text, 2,048 as float32) and are only ever used for one
-- operation -- "multiply them all by a query vector" -- which numpy does over a
-- memmap in milliseconds. `face.emb_row` is the row number in that file; see
-- vector_store.py.
--
-- Face quality thresholds are NOT applied here either. This is the raw layer:
-- every face the scanner found is stored, with its det_score, and callers
-- filter in their WHERE clause. Index wide, query strict -- a face that was
-- never written can never be found again.

CREATE TABLE IF NOT EXISTS schema_meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS organization (
  org_id          INTEGER PRIMARY KEY,
  slug            TEXT NOT NULL UNIQUE,
  name            TEXT NOT NULL,
  external_source TEXT,
  synced_at       TEXT
);

-- An event is what the website calls a race: one gallery, possibly several
-- albums (the Redmond half had six camera locations).
CREATE TABLE IF NOT EXISTS event (
  event_id        INTEGER PRIMARY KEY,
  slug            TEXT NOT NULL UNIQUE,
  label           TEXT NOT NULL UNIQUE,
  event_date      TEXT,
  kind            TEXT,
  org_id          INTEGER REFERENCES organization(org_id),
  cover_image     TEXT,
  -- Bib OCR is per event: a picnic album has no bibs, so running the torso
  -- crops there only burns time and invents numbers out of shirt artwork.
  bib_ocr_enabled INTEGER NOT NULL DEFAULT 1,
  -- Full-match regex for this race's bib format, e.g. [A-Z]\d{2}. Applied when
  -- reads are used, not when they are stored, so fixing the pattern does not
  -- need a re-scan.
  bib_pattern     TEXT,
  -- JSON [[keyword, division], ...], matched in order against the text printed
  -- under the bib.
  divisions_json  TEXT
);

CREATE TABLE IF NOT EXISTS album (
  album_id       INTEGER PRIMARY KEY,
  event_id       INTEGER NOT NULL REFERENCES event(event_id),
  title          TEXT,
  source_url     TEXT,
  provider       TEXT NOT NULL DEFAULT 'unknown',  -- google_photos | runsignup | ...
  -- Which JSON report this album was ingested from, so a re-ingest updates in
  -- place instead of duplicating.
  report_file    TEXT UNIQUE,
  -- Pinned with the vectors: embeddings from different models must never be
  -- compared, so a merge or a model change can check before mixing rows.
  model_name     TEXT,
  det_size       INTEGER,
  -- Rows [emb_row_start, emb_row_end) in the vector file. Allocated
  -- contiguously per album, which makes "search only this album" a slice.
  emb_row_start  INTEGER,
  emb_row_end    INTEGER,
  scan_state     TEXT NOT NULL DEFAULT 'ready',    -- scanning | ready | failed
  scanned_at     TEXT,
  -- Set when the source album stops serving its photos (shared Google album
  -- un-shared, Drive folder deleted). Hides it without deleting what we know.
  unavailable_at TEXT
);

-- The same photo can be listed by two albums; each listing is its own row, so
-- an album is always a faithful list of what it contains.
CREATE TABLE IF NOT EXISTS photo (
  photo_id       INTEGER PRIMARY KEY,
  album_id       INTEGER NOT NULL REFERENCES album(album_id),
  source_url     TEXT NOT NULL,
  external_id    TEXT,
  file_name      TEXT,
  width          INTEGER,
  height         INTEGER,
  media_index    INTEGER,
  status         TEXT,
  taken_at       TEXT,
  unavailable_at TEXT,
  -- 'image' or 'video'. A video is listed and played but never scanned: a
  -- face in a moving frame is blurrier than any photograph of the same person
  -- and would only add noise to the clustering.
  kind           TEXT NOT NULL DEFAULT 'image',
  duration_ms    INTEGER,
  UNIQUE (album_id, source_url)
);

CREATE TABLE IF NOT EXISTS face (
  face_id   INTEGER PRIMARY KEY,
  photo_id  INTEGER NOT NULL REFERENCES photo(photo_id),
  -- The scanner's own id for this face ("face_0001"), kept for provenance and
  -- for matching rows back to an exported report.
  face_ref  TEXT,
  face_hash TEXT NOT NULL,
  det_score REAL,
  -- Variance of the Laplacian over a 112x112 crop of this face: how much
  -- detail it holds. Null for faces scanned before the measure existed.
  -- See face_quality.py -- a low value means a face on a projection screen
  -- or in a blurred background, which must not start a person of its own.
  sharpness REAL,
  -- Null for the 54% of faces scanned before bboxes were persisted; those fall
  -- back to re-detecting when a crop is needed.
  bbox_l    INTEGER,
  bbox_t    INTEGER,
  bbox_r    INTEGER,
  bbox_b    INTEGER,
  emb_row   INTEGER UNIQUE,
  -- A photo never holds the same embedding twice (verified across all 184,553
  -- scanned faces), so this is the natural idempotency key for re-ingest.
  UNIQUE (photo_id, face_hash)
);

-- Numbers OCR'd from the torso crop under one face. Stored exactly as read:
-- the race's bib pattern and division rules are applied by the reader.
CREATE TABLE IF NOT EXISTS face_bib (
  face_id    INTEGER NOT NULL REFERENCES face(face_id),
  number     TEXT NOT NULL,
  confidence REAL,
  label      TEXT,   -- text printed under the number (division, team, ...)
  dx         REAL,   -- offset from the face centre, in face widths
  PRIMARY KEY (face_id, number)
);

-- Numbers read anywhere in the photo, not tied to a face.
CREATE TABLE IF NOT EXISTS photo_bib (
  photo_id   INTEGER NOT NULL REFERENCES photo(photo_id),
  number     TEXT NOT NULL,
  confidence REAL,
  PRIMARY KEY (photo_id, number)
);

-- A long-lived identity. No name is stored: the gallery shows faces, and
-- membership is a label, so a name would add exposure without adding function.
CREATE TABLE IF NOT EXISTS person (
  person_id  TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  -- active | hidden | merged
  status     TEXT NOT NULL DEFAULT 'active',
  -- Set when somebody said this grouping and another are one person: the id
  -- they were merged into. No face moves, so this comes back whole. See
  -- identity_merge.py.
  merged_into TEXT
);

CREATE TABLE IF NOT EXISTS person_face (
  person_id TEXT NOT NULL REFERENCES person(person_id),
  face_id   INTEGER NOT NULL UNIQUE REFERENCES face(face_id),
  source    TEXT NOT NULL DEFAULT 'auto'  -- auto | manual
);

-- Derived per-person, per-event summary: what the gallery card shows.
CREATE TABLE IF NOT EXISTS person_event (
  person_id   TEXT NOT NULL REFERENCES person(person_id),
  event_id    INTEGER NOT NULL REFERENCES event(event_id),
  photo_count INTEGER NOT NULL DEFAULT 0,
  face_count  INTEGER NOT NULL DEFAULT 0,
  bib         TEXT,
  -- How many of this person's faces were read with that number: the gallery
  -- shows it, and it is the evidence behind the number.
  bib_support INTEGER,
  division    TEXT,
  -- The card's face as the clustering produced it. Needed because the albums
  -- scanned before boxes were persisted (54% of faces) cannot have a crop
  -- computed from the database -- only the sidecar knows where that face was.
  rep_json    TEXT,
  PRIMARY KEY (person_id, event_id)
);

CREATE TABLE IF NOT EXISTS person_org (
  person_id  TEXT NOT NULL REFERENCES person(person_id),
  org_id     INTEGER NOT NULL REFERENCES organization(org_id),
  source     TEXT NOT NULL,
  confidence REAL,
  since      TEXT,
  until      TEXT,
  PRIMARY KEY (person_id, org_id)
);

-- Roster rows as the external source gave them. Names live here, not on
-- `person`, so clearing this table removes every name we ever held.
CREATE TABLE IF NOT EXISTS roster_member (
  org_id       INTEGER NOT NULL REFERENCES organization(org_id),
  source_kind  TEXT NOT NULL,              -- file | drive | api
  external_id  TEXT NOT NULL,
  event_id     INTEGER REFERENCES event(event_id),
  bib          TEXT,
  payload_json TEXT,
  source_ref   TEXT,                       -- which file/version/endpoint this came from
  synced_at    TEXT NOT NULL,
  PRIMARY KEY (org_id, external_id, event_id)
);

-- Manual identity corrections, append-only. Clustering can be re-run from
-- scratch; these cannot be recomputed, so they are replayed on top.
CREATE TABLE IF NOT EXISTS identity_edit (
  id           INTEGER PRIMARY KEY,
  ts           TEXT NOT NULL,
  action       TEXT NOT NULL,              -- merge | split | assign | org
  payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_photo_source_url  ON photo(source_url);
CREATE INDEX IF NOT EXISTS idx_photo_album       ON photo(album_id);
CREATE INDEX IF NOT EXISTS idx_face_photo        ON face(photo_id);
CREATE INDEX IF NOT EXISTS idx_face_hash         ON face(face_hash);
CREATE INDEX IF NOT EXISTS idx_face_bib_number   ON face_bib(number);
CREATE INDEX IF NOT EXISTS idx_photo_bib_number  ON photo_bib(number);
CREATE INDEX IF NOT EXISTS idx_person_face_pid   ON person_face(person_id);
CREATE INDEX IF NOT EXISTS idx_person_event_eid  ON person_event(event_id);
CREATE INDEX IF NOT EXISTS idx_album_event       ON album(event_id);
CREATE INDEX IF NOT EXISTS idx_roster_bib        ON roster_member(event_id, bib);
