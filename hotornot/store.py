"""Append-only SQLite store: the single source of truth.

Every judgment (model or human) is one row in `comparisons`, stored in the
order it was SHOWN (first = Image A, second = Image B), with the raw label
logits. Everything else (debiased probabilities, Bradley-Terry fits, queues,
stratified summaries) is derived from these rows and can be recomputed or
thrown away without re-running the model.

Tables
  runs            provenance for a batch / scheduler session (config, code version)
  prompts         versioned prompt text per scale; prompt_id = "<scale>.v<version>"
  photos          content hash of each photo file (a re-pulled photo is a new photo)
  comparisons     one row per judgment (the raw data)
  seed_snapshots  each load of the CAMA seed file (column map, file hash)
  seed_rows       normalized seed values per snapshot: neighborhood, grade, ages...
  fits, fit_scores  optional cache of derived fits (disposable)

Stratifications are joins at analysis time (comparisons x seed_rows), so a
redrawn neighborhood map or a new grade extract is a new snapshot, not a
re-run. The unique index on model calls enforces the "deterministic judge"
rule: the same model + prompt + layout + resolution + photos in the same order
is stored once, and a repeat request is answered from the store.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        INTEGER PRIMARY KEY,
    started_at    TEXT NOT NULL,
    kind          TEXT NOT NULL,          -- probe / pilot / scheduler / game
    config_json   TEXT,
    code_version  TEXT,
    note          TEXT
);

CREATE TABLE IF NOT EXISTS prompts (
    prompt_id     TEXT PRIMARY KEY,       -- "<scale>.v<version>"
    scale         TEXT NOT NULL,
    version       INTEGER NOT NULL,
    text          TEXT NOT NULL,          -- exactly what the judge (model or human) sees
    sha256        TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS photos (
    -- one row per (image content, folio): the same file can be attached to
    -- several folios (duplex halves, townhome rows share one building photo)
    photo_sha256  TEXT NOT NULL,
    folio_id      TEXT NOT NULL,
    path          TEXT,
    width         INTEGER,
    height        INTEGER,
    photo_date    TEXT,
    first_seen    TEXT NOT NULL,
    PRIMARY KEY (photo_sha256, folio_id)
);
CREATE INDEX IF NOT EXISTS ix_photos_folio ON photos(folio_id);

CREATE TABLE IF NOT EXISTS comparisons (
    comparison_id INTEGER PRIMARY KEY,
    run_id        INTEGER REFERENCES runs(run_id),
    scale         TEXT NOT NULL,
    prompt_id     TEXT NOT NULL REFERENCES prompts(prompt_id),
    folio_first   TEXT NOT NULL,          -- shown as Image A
    folio_second  TEXT NOT NULL,          -- shown as Image B
    photo_first   TEXT NOT NULL,          -- photos.photo_sha256
    photo_second  TEXT NOT NULL,
    judge_type    TEXT NOT NULL CHECK (judge_type IN ('model', 'human')),
    judge_id      TEXT NOT NULL,          -- model id + quantization, or a player id
    layout        TEXT,                   -- images-first / question-first (model)
    max_pixels    INTEGER,
    menu          TEXT NOT NULL,          -- 'AB' or 'ABCD'
    logit_a       REAL,                   -- raw label logits (model)
    logit_b       REAL,
    logit_c       REAL,
    logit_d       REAL,
    choice        TEXT,                   -- 'A'/'B'/'C'/'D' (human; derived for model)
    response_ms   INTEGER,                -- human decision time
    seconds       REAL,                   -- model wall time
    source        TEXT,                   -- probe / bootstrap / eig / targeted / random / bridge / game
    priority      REAL,                   -- scheduler score at selection, if any
    created_at    TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_model_call ON comparisons
    (scale, prompt_id, judge_id, layout, max_pixels, menu, photo_first, photo_second,
     folio_first, folio_second)
    WHERE judge_type = 'model';
CREATE INDEX IF NOT EXISTS ix_cmp_photos ON comparisons(scale, prompt_id, photo_first, photo_second);
CREATE INDEX IF NOT EXISTS ix_cmp_first  ON comparisons(scale, folio_first);
CREATE INDEX IF NOT EXISTS ix_cmp_second ON comparisons(scale, folio_second);

CREATE TABLE IF NOT EXISTS screens (
    -- single-image yes/no checks (photo usability gates, e.g. "is the house
    -- clearly visible?"). Same determinism rule as comparisons: keyed on the
    -- photo's pixels, so a repeat is answered from the store.
    screen_id     INTEGER PRIMARY KEY,
    run_id        INTEGER REFERENCES runs(run_id),
    prompt_id     TEXT NOT NULL REFERENCES prompts(prompt_id),
    folio_id      TEXT NOT NULL,          -- folio the photo was looked up under
    photo_sha256  TEXT NOT NULL,
    judge_id      TEXT NOT NULL,
    max_pixels    INTEGER,
    logit_yes     REAL,                   -- raw label logits (A = Yes, B = No)
    logit_no      REAL,
    seconds       REAL,
    created_at    TEXT NOT NULL
);
-- max_pixels is coalesced because NULLs never collide in a SQLite unique index
CREATE UNIQUE INDEX IF NOT EXISTS ux_screen_call ON screens
    (prompt_id, judge_id, ifnull(max_pixels, -1), photo_sha256);

CREATE TABLE IF NOT EXISTS seed_snapshots (
    snapshot_id     INTEGER PRIMARY KEY,
    loaded_at       TEXT NOT NULL,
    source_file     TEXT,
    file_sha256     TEXT,
    column_map_json TEXT
);

CREATE TABLE IF NOT EXISTS seed_rows (
    snapshot_id     INTEGER NOT NULL REFERENCES seed_snapshots(snapshot_id),
    folio_id        TEXT NOT NULL,
    neighborhood    TEXT,
    grade           TEXT,
    grade_rank      REAL,
    year_built      REAL,
    effective_year  REAL,
    actual_age      REAL,
    effective_age   REAL,
    ea_gap          REAL,                 -- actual_age - effective_age (renovation / upkeep beyond age)
    photo_date      TEXT,
    photo_sha256    TEXT,
    extra_json      TEXT,
    PRIMARY KEY (snapshot_id, folio_id)
);

CREATE TABLE IF NOT EXISTS fits (
    fit_id        INTEGER PRIMARY KEY,
    created_at    TEXT NOT NULL,
    scale         TEXT NOT NULL,
    prompt_id     TEXT,
    method        TEXT NOT NULL,
    filter_json   TEXT,
    params_json   TEXT,
    n_comparisons INTEGER
);
CREATE TABLE IF NOT EXISTS fit_scores (
    fit_id        INTEGER NOT NULL REFERENCES fits(fit_id),
    folio_id      TEXT NOT NULL,
    score         REAL,
    se            REAL,
    n_comparisons INTEGER,
    PRIMARY KEY (fit_id, folio_id)
);

-- runtime (hotornot/runtime.py). All append-only: a campaign's spec is
-- versioned (pinned fields may never change), control commands and run events
-- are logs; current state is the latest row.
CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id   TEXT NOT NULL,
    version       INTEGER NOT NULL,
    created_at    TEXT NOT NULL,
    spec_json     TEXT NOT NULL,
    pin_sha256    TEXT NOT NULL,          -- hash of the pinned fields; equal across versions
    PRIMARY KEY (campaign_id, version)
);
CREATE TABLE IF NOT EXISTS campaign_photos (
    campaign_id   TEXT NOT NULL,
    folio_id      TEXT NOT NULL,          -- parcel id
    photo_sha256  TEXT NOT NULL,
    path          TEXT NOT NULL,
    cell          TEXT,                   -- matchmaking cell (e.g. grade x decade); NULL = no-CAMA
    warm          REAL,                   -- warm-start score, matchmaking only; never fitted
    added_at      TEXT NOT NULL,
    PRIMARY KEY (campaign_id, folio_id)
);
CREATE TABLE IF NOT EXISTS control (
    control_id    INTEGER PRIMARY KEY,
    campaign_id   TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    command       TEXT NOT NULL,          -- pause / resume / stop / drain
    args_json     TEXT,
    origin        TEXT                    -- cli / app / mcp / test
);
CREATE TABLE IF NOT EXISTS run_events (
    event_id      INTEGER PRIMARY KEY,
    campaign_id   TEXT NOT NULL,
    run_id        INTEGER,
    created_at    TEXT NOT NULL,
    event         TEXT NOT NULL,
    detail_json   TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_campaign ON run_events(campaign_id, event_id);
"""

SEED_COLUMNS = ["folio_id", "neighborhood", "grade", "grade_rank", "year_built",
                "effective_year", "actual_age", "effective_age", "ea_gap", "photo_date",
                "photo_sha256"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_version(repo_dir: Path = Path(__file__).resolve().parents[1]) -> str:
    try:
        out = subprocess.run(["git", "-C", str(repo_dir), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # timeout: the run loop and a control client (CLI, app, MCP) write the
        # same file; WAL allows one writer at a time, so wait instead of failing
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        # WAL: a notebook can read while a long run is writing.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._photo_cache: dict[tuple, str] = {}

    def close(self):
        self.conn.close()

    # -- provenance -------------------------------------------------------------

    def start_run(self, kind: str, config: Optional[dict] = None, note: str = "") -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (started_at, kind, config_json, code_version, note) VALUES (?,?,?,?,?)",
            (_now(), kind, json.dumps(config or {}, default=str), code_version(), note))
        self.conn.commit()
        return cur.lastrowid

    def register_prompt(self, scale: str, version: int, text: str) -> str:
        """Idempotent. Refuses to silently change the text of an existing version."""
        prompt_id = f"{scale}.v{version}"
        digest = sha256_text(text)
        row = self.conn.execute("SELECT sha256 FROM prompts WHERE prompt_id=?", (prompt_id,)).fetchone()
        if row is None:
            self.conn.execute(
                "INSERT INTO prompts (prompt_id, scale, version, text, sha256, created_at) VALUES (?,?,?,?,?,?)",
                (prompt_id, scale, version, text, digest, _now()))
            self.conn.commit()
        elif row["sha256"] != digest:
            raise ValueError(
                f"Prompt {prompt_id} already exists with different text. Bump the version "
                f"in scales.toml instead of editing a version in place.")
        return prompt_id

    def register_photo(self, path, folio_id: str, photo_date: Optional[str] = None) -> str:
        path = Path(path)
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if key in self._photo_cache:
            return self._photo_cache[key]
        digest = sha256_file(path)
        width = height = None
        try:
            from PIL import Image
            with Image.open(path) as im:
                width, height = im.size
        except Exception:
            pass
        self.conn.execute(
            "INSERT OR IGNORE INTO photos (photo_sha256, folio_id, path, width, height, photo_date, first_seen) "
            "VALUES (?,?,?,?,?,?,?)",
            (digest, str(folio_id), str(path), width, height, photo_date, _now()))
        self.conn.commit()
        self._photo_cache[key] = digest
        return digest

    # -- comparisons -------------------------------------------------------------

    def find_model_call(self, scale, prompt_id, judge_id, layout, max_pixels, menu,
                        photo_first, photo_second) -> Optional[sqlite3.Row]:
        """Any stored model call on these exact images in this order. Keyed on
        pixels, not folios: identical photos give identical logits."""
        return self.conn.execute(
            "SELECT * FROM comparisons WHERE judge_type='model' AND scale=? AND prompt_id=? "
            "AND judge_id=? AND layout IS ? AND max_pixels IS ? AND menu=? "
            "AND photo_first=? AND photo_second=? LIMIT 1",
            (scale, prompt_id, judge_id, layout, max_pixels, menu, photo_first, photo_second),
        ).fetchone()

    def add_model_comparison(self, *, run_id, scale, prompt_id, folio_first, folio_second,
                             photo_first, photo_second, judge_id, layout, max_pixels, menu,
                             logits: dict, seconds=None, source="probe", priority=None) -> Optional[int]:
        """`logits` uses canonical keys first/second/both/neither. Returns None if
        this exact call is already stored."""
        labels = {"first": "A", "second": "B", "both": "C", "neither": "D"}
        present = {k: v for k, v in logits.items() if v is not None}
        choice = labels[max(present, key=present.get)] if present else None
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO comparisons (run_id, scale, prompt_id, folio_first, folio_second, "
            "photo_first, photo_second, judge_type, judge_id, layout, max_pixels, menu, "
            "logit_a, logit_b, logit_c, logit_d, choice, seconds, source, priority, created_at) "
            "VALUES (?,?,?,?,?,?,?,'model',?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, scale, prompt_id, str(folio_first), str(folio_second), photo_first, photo_second,
             judge_id, layout, max_pixels, menu, logits.get("first"), logits.get("second"),
             logits.get("both"), logits.get("neither"), choice, seconds, source, priority, _now()))
        self.conn.commit()
        return cur.lastrowid if cur.rowcount else None

    def add_human_comparison(self, *, run_id, scale, prompt_id, folio_first, folio_second,
                             photo_first, photo_second, judge_id, menu, choice,
                             response_ms=None, source="game") -> int:
        cur = self.conn.execute(
            "INSERT INTO comparisons (run_id, scale, prompt_id, folio_first, folio_second, "
            "photo_first, photo_second, judge_type, judge_id, menu, choice, response_ms, source, created_at) "
            "VALUES (?,?,?,?,?,?,?,'human',?,?,?,?,?,?)",
            (run_id, scale, prompt_id, str(folio_first), str(folio_second), photo_first, photo_second,
             judge_id, menu, choice, response_ms, source, _now()))
        self.conn.commit()
        return cur.lastrowid

    def copy_prompt_results(self, src_prompt_id: str, dst_scale: str, dst_prompt_id: str) -> int:
        """Copy model comparisons from one prompt to another with IDENTICAL text
        (e.g. a variant promoted to a scale's canonical version). Refuses if the
        texts differ, since the logits would then not be valid for the new prompt."""
        src = self.conn.execute("SELECT sha256 FROM prompts WHERE prompt_id=?", (src_prompt_id,)).fetchone()
        dst = self.conn.execute("SELECT sha256 FROM prompts WHERE prompt_id=?", (dst_prompt_id,)).fetchone()
        if src is None or dst is None:
            raise LookupError(f"unknown prompt: {src_prompt_id if src is None else dst_prompt_id}")
        if src["sha256"] != dst["sha256"]:
            raise ValueError(f"{src_prompt_id} and {dst_prompt_id} have different text; not copying")
        run_id = self.start_run("migration", {"copy_from": src_prompt_id, "copy_to": dst_prompt_id},
                                note="identical prompt text; logits reused")
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO comparisons (run_id, scale, prompt_id, folio_first, folio_second, "
            "photo_first, photo_second, judge_type, judge_id, layout, max_pixels, menu, logit_a, logit_b, "
            "logit_c, logit_d, choice, seconds, source, priority, created_at) "
            "SELECT ?, ?, ?, folio_first, folio_second, photo_first, photo_second, judge_type, judge_id, "
            "layout, max_pixels, menu, logit_a, logit_b, logit_c, logit_d, choice, seconds, source, priority, "
            "created_at FROM comparisons WHERE prompt_id=? AND judge_type='model'",
            (run_id, dst_scale, dst_prompt_id, src_prompt_id))
        self.conn.commit()
        return cur.rowcount

    def comparisons(self, scale=None, prompt_id=None, judge_type=None, where: str = "",
                    params: tuple = (), temperature: float = 1.0) -> pd.DataFrame:
        """Raw comparisons plus `p_first`: P(first beats second) on the two-way
        A/B scale. For models it is softmax(logit_a, logit_b)/T (also for ABCD
        rows: the both/neither mass is dropped); for humans, 1/0 from `choice`
        (NaN for C/D). Re-derivable at any temperature without re-running."""
        clauses, args = [], []
        for col, val in (("scale", scale), ("prompt_id", prompt_id), ("judge_type", judge_type)):
            if val is not None:
                clauses.append(f"{col}=?")
                args.append(val)
        if where:
            clauses.append(f"({where})")
            args.extend(params)
        sql = "SELECT * FROM comparisons" + (" WHERE " + " AND ".join(clauses) if clauses else "")
        df = pd.read_sql_query(sql, self.conn, params=args)
        if df.empty:
            df["p_first"] = []
            return df

        def p_first(r):
            if r["judge_type"] == "model" and pd.notna(r["logit_a"]) and pd.notna(r["logit_b"]):
                return 1.0 / (1.0 + math.exp(-(r["logit_a"] - r["logit_b"]) / temperature))
            return {"A": 1.0, "B": 0.0}.get(r["choice"], float("nan"))

        df["p_first"] = df.apply(p_first, axis=1)
        return df

    # -- screens (single-image yes/no checks) --------------------------------------

    def find_screen(self, prompt_id, judge_id, max_pixels, photo_sha256) -> Optional[sqlite3.Row]:
        """Any stored screen call on these exact pixels. Keyed on the photo
        hash, not the folio: identical photos give identical logits."""
        return self.conn.execute(
            "SELECT * FROM screens WHERE prompt_id=? AND judge_id=? AND max_pixels IS ? "
            "AND photo_sha256=? LIMIT 1",
            (prompt_id, judge_id, max_pixels, photo_sha256)).fetchone()

    def add_screen(self, *, run_id, prompt_id, folio_id, photo_sha256, judge_id,
                   max_pixels, logit_yes, logit_no, seconds=None) -> Optional[int]:
        """Returns None if this exact call is already stored."""
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO screens (run_id, prompt_id, folio_id, photo_sha256, "
            "judge_id, max_pixels, logit_yes, logit_no, seconds, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, prompt_id, str(folio_id), photo_sha256, judge_id, max_pixels,
             logit_yes, logit_no, seconds, _now()))
        self.conn.commit()
        return cur.lastrowid if cur.rowcount else None

    def screens(self, prompt_id=None, temperature: float = 1.0) -> pd.DataFrame:
        """Stored screen calls, with p_yes re-derived from the raw logits."""
        sql = "SELECT * FROM screens" + (" WHERE prompt_id=?" if prompt_id else "")
        df = pd.read_sql_query(sql, self.conn, params=(prompt_id,) if prompt_id else ())
        if df.empty:
            df["p_yes"] = []
            return df
        df["p_yes"] = ((df.logit_yes - df.logit_no) / temperature).map(
            lambda d: 1.0 / (1.0 + math.exp(-d)) if pd.notna(d) else float("nan"))
        return df

    # -- seed snapshots ------------------------------------------------------------

    def snapshot_seed(self, seed: pd.DataFrame, source_file=None, column_map: Optional[dict] = None) -> int:
        """Store a normalized seed table (see seed.load_seed). Returns snapshot_id."""
        file_hash = sha256_file(source_file) if source_file and Path(source_file).exists() else None
        cur = self.conn.execute(
            "INSERT INTO seed_snapshots (loaded_at, source_file, file_sha256, column_map_json) VALUES (?,?,?,?)",
            (_now(), str(source_file) if source_file else None, file_hash, json.dumps(column_map or {})))
        snap = cur.lastrowid
        extra_cols = [c for c in seed.columns if c not in SEED_COLUMNS]
        rows = []
        for r in seed.to_dict("records"):
            vals = [None if (isinstance(r.get(c), float) and math.isnan(r.get(c))) else r.get(c)
                    for c in SEED_COLUMNS]
            vals = [str(v) if c in ("folio_id", "neighborhood", "grade", "photo_date", "photo_sha256") and v is not None
                    else v for c, v in zip(SEED_COLUMNS, vals)]
            extra = {c: r[c] for c in extra_cols if pd.notna(r[c])}
            rows.append((snap, *vals, json.dumps(extra, default=str)))
        self.conn.executemany(
            f"INSERT INTO seed_rows (snapshot_id, {', '.join(SEED_COLUMNS)}, extra_json) "
            f"VALUES ({', '.join('?' * (len(SEED_COLUMNS) + 2))})", rows)
        self.conn.commit()
        return snap

    def seed(self, snapshot_id: Optional[int] = None) -> pd.DataFrame:
        if snapshot_id is None:
            row = self.conn.execute("SELECT MAX(snapshot_id) AS s FROM seed_snapshots").fetchone()
            snapshot_id = row["s"]
            if snapshot_id is None:
                raise LookupError("No seed snapshot loaded yet.")
        return pd.read_sql_query("SELECT * FROM seed_rows WHERE snapshot_id=?", self.conn,
                                 params=(snapshot_id,))
