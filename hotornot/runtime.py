"""The run loop: a long-running, pausable, resumable campaign runner.

The store is the checkpoint. Every judgment commits before the next starts;
the queue, the fit and the posterior are rebuilt from the store on start and
after every batch, so a kill, crash or reboot loses at most the call in flight.

Pieces
  CampaignSpec      what a campaign is. Pinned fields (judge, prompt, layout,
                    resolution, menu, screen, seed) can never change once set;
                    budget and scheduler knobs can, as a new spec version.
  create_campaign   registers the spec and the campaign's photos (parcel id ->
                    file), with optional matchmaking cell / warm start.
  send_control      pause / resume / stop / drain, from any process (CLI, app,
                    MCP) -- a row in `control`, read by the loop between calls.
  Runner.run        screens unscreened photos, bootstraps a connected graph,
                    then plans batches with schedule.plan_batch until a
                    stopping rule fires. Writes a heartbeat JSON file and
                    `run_events` rows.
  status            what a client shows: spec, counts, latest events, heartbeat.

The model is behind two small adapters (PairCaller, Screener) so the loop runs
the same against the real VLM (RecordingPairCaller / RecordingScreener) or a
simulated judge (tests/runtime_check.py).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
import pandas as pd

from .clock import awake_seconds
from .fit import fit
from .schedule import SchedulerConfig, judged_pairs, plan_batch, state_from_fit
from .store import Store, _now

PINNED = ("scale", "prompt_id", "polarity", "judge_id", "layout", "max_pixels", "menu",
          "screen_prompt_id", "rng_seed")
COMMANDS = ("pause", "resume", "stop", "drain")


class PinMismatch(ValueError):
    """A campaign was started with a different judge, prompt or other pinned field."""


@dataclass
class CampaignSpec:
    campaign_id: str
    # pinned: a different value is a different judge or design, so a new campaign
    scale: str
    prompt_id: str
    judge_id: str
    polarity: int = 1
    layout: str = "question-first"
    max_pixels: Optional[int] = None
    menu: str = "AB"
    screen_prompt_id: Optional[str] = None
    rng_seed: int = 0
    # adjustable: budget, stopping and scheduler knobs
    batch_size: int = 200                 # also the refit cadence
    max_calls: Optional[int] = None       # pair calls made by this campaign
    max_gpu_hours: Optional[float] = None # model seconds spent by this campaign (pairs + screens)
    min_gain: float = 1e-3                # stop when the best available gain falls below this
    target_mean_se: Optional[float] = None
    screen_floor: float = 0.05            # planner weight floor for low visible_p photos
    tau: float = 3.0                      # prior SD of scores (logits)
    scheduler: dict = field(default_factory=dict)   # SchedulerConfig overrides

    def pin(self) -> dict:
        return {k: getattr(self, k) for k in PINNED}

    def pin_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.pin(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_json(cls, s: str) -> "CampaignSpec":
        d = json.loads(s)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# -- campaign registry ----------------------------------------------------------------

def load_spec(store: Store, campaign_id: str) -> Optional[CampaignSpec]:
    row = store.conn.execute(
        "SELECT spec_json FROM campaigns WHERE campaign_id=? ORDER BY version DESC LIMIT 1",
        (campaign_id,)).fetchone()
    return CampaignSpec.from_json(row["spec_json"]) if row else None


def save_spec(store: Store, spec: CampaignSpec) -> int:
    """New spec version. Refuses a change to any pinned field."""
    old = load_spec(store, spec.campaign_id)
    if old is not None:
        diff = {k: (getattr(old, k), getattr(spec, k)) for k in PINNED
                if getattr(old, k) != getattr(spec, k)}
        if diff:
            raise PinMismatch(
                f"campaign {spec.campaign_id!r} is pinned; these fields differ "
                f"(stored, requested): {diff}. Start a new campaign instead.")
        if asdict(old) == asdict(spec):
            return _version(store, spec.campaign_id)
    v = _version(store, spec.campaign_id) + 1
    store.conn.execute(
        "INSERT INTO campaigns (campaign_id, version, created_at, spec_json, pin_sha256) VALUES (?,?,?,?,?)",
        (spec.campaign_id, v, _now(), json.dumps(asdict(spec), sort_keys=True), spec.pin_sha256()))
    store.conn.commit()
    return v


def _version(store, campaign_id) -> int:
    row = store.conn.execute("SELECT max(version) AS v FROM campaigns WHERE campaign_id=?",
                             (campaign_id,)).fetchone()
    return int(row["v"] or 0)


def create_campaign(store: Store, spec: CampaignSpec, photos: pd.DataFrame) -> int:
    """Register (or extend) a campaign. `photos`: folio_id, path, optional cell, warm.
    Photos already registered for the campaign are left as they are."""
    save_spec(store, spec)
    have = {r["folio_id"] for r in store.conn.execute(
        "SELECT folio_id FROM campaign_photos WHERE campaign_id=?", (spec.campaign_id,))}
    added = 0
    for r in photos.itertuples(index=False):
        fid = str(r.folio_id)
        if fid in have:
            continue
        sha = store.register_photo(r.path, fid)
        cell = getattr(r, "cell", None)
        warm = getattr(r, "warm", None)
        store.conn.execute(
            "INSERT INTO campaign_photos (campaign_id, folio_id, photo_sha256, path, cell, warm, added_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (spec.campaign_id, fid, sha, str(r.path), None if pd.isna(cell) else str(cell),
             None if warm is None or pd.isna(warm) else float(warm), _now()))
        added += 1
    store.conn.commit()
    return added


def campaign_photos(store: Store, campaign_id: str) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM campaign_photos WHERE campaign_id=? ORDER BY folio_id",
                             store.conn, params=(campaign_id,))


def pinned_comparisons(store: Store, spec: CampaignSpec, photos: Optional[set] = None) -> pd.DataFrame:
    """Model comparisons that match everything the campaign pins, between
    photos (content hashes) in `photos` (default: the campaign's photos)."""
    c = store.comparisons(
        scale=spec.scale, prompt_id=spec.prompt_id, judge_type="model",
        where="judge_id=? AND layout IS ? AND max_pixels IS ? AND menu=?",
        params=(spec.judge_id, spec.layout, spec.max_pixels, spec.menu))
    if c.empty:
        return c
    keep = photos if photos is not None else set(campaign_photos(store, spec.campaign_id).photo_sha256)
    return c[c.photo_first.isin(keep) & c.photo_second.isin(keep)]


# -- control and events ---------------------------------------------------------------

def send_control(store: Store, campaign_id: str, command: str, origin: str = "cli", **args) -> int:
    if command not in COMMANDS:
        raise ValueError(f"unknown command {command!r}; one of {COMMANDS}")
    cur = store.conn.execute(
        "INSERT INTO control (campaign_id, created_at, command, args_json, origin) VALUES (?,?,?,?,?)",
        (campaign_id, _now(), command, json.dumps(args), origin))
    store.conn.commit()
    return cur.lastrowid


def events(store: Store, campaign_id: str, limit: int = 50) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM run_events WHERE campaign_id=? ORDER BY event_id DESC LIMIT ?",
        store.conn, params=(campaign_id, limit))


def heartbeat_path(store: Store, campaign_id: str) -> Path:
    return store.path.parent / f"{campaign_id}.heartbeat.json"


class AlreadyRunning(RuntimeError):
    """Another live process is running this campaign."""


def pid_alive(pid) -> bool:
    """True if a process with this id exists. On Windows this must not use
    os.kill(pid, 0): there, any signal other than CTRL_C/CTRL_BREAK terminates
    the process."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def active_runner(store: Store, campaign_id: str) -> Optional[int]:
    """pid of a live process that holds this campaign (state running or paused
    in the heartbeat), else None. A heartbeat left 'running' by a killed
    process doesn't count."""
    hb = heartbeat_path(store, campaign_id)
    if not hb.exists():
        return None
    try:
        beat = json.loads(hb.read_text())
    except (OSError, ValueError):
        return None
    if beat.get("state") not in ("running", "paused", "draining", "stopping", "starting"):
        return None
    pid = beat.get("pid")
    if pid == os.getpid():
        return None
    return int(pid) if pid_alive(pid) else None


def status(store: Store, campaign_id: str) -> dict:
    spec = load_spec(store, campaign_id)
    if spec is None:
        raise LookupError(f"no campaign {campaign_id!r}")
    hb = heartbeat_path(store, campaign_id)
    beat = json.loads(hb.read_text()) if hb.exists() else None
    ev = events(store, campaign_id, 10)
    return {"spec": asdict(spec), "photos": len(campaign_photos(store, campaign_id)),
            "usage": usage(store, spec), "heartbeat": beat,
            "active_pid": active_runner(store, campaign_id),
            "recent_events": ev[["created_at", "event", "detail_json"]].to_dict("records")}


def _campaign_runs(store: Store, campaign_id: str) -> list[int]:
    return [r["run_id"] for r in store.conn.execute(
        "SELECT run_id FROM runs WHERE kind='scheduler' AND note=?", (campaign_id,))]


def usage(store: Store, spec: CampaignSpec) -> dict:
    """Calls and model seconds spent by this campaign's own runs."""
    runs = _campaign_runs(store, spec.campaign_id)
    if not runs:
        return {"pair_calls": 0, "screen_calls": 0, "gpu_hours": 0.0}
    q = ",".join("?" * len(runs))
    pc, ps = store.conn.execute(
        f"SELECT count(*), coalesce(sum(seconds),0) FROM comparisons WHERE run_id IN ({q}) "
        f"AND judge_type='model' AND source != 'photo_dup'", runs).fetchone()
    sc, ss = store.conn.execute(
        f"SELECT count(*), coalesce(sum(seconds),0) FROM screens WHERE run_id IN ({q})", runs).fetchone()
    return {"pair_calls": int(pc), "screen_calls": int(sc), "gpu_hours": float(ps + ss) / 3600}


# -- model adapters ----------------------------------------------------------------------

class PairCaller(Protocol):
    def compare(self, first: dict, second: dict, source: str, priority: float) -> tuple[bool, float]:
        """Judge `first` (shown as Image A) vs `second`; append to the store.
        Returns (cached, model_seconds). first/second: folio_id, path, photo_sha256."""

    def bind(self, run_id: int) -> None: ...

    def release(self) -> None: ...


class Screener(Protocol):
    def screen(self, photo: dict) -> tuple[bool, float]:
        """Screen one photo; append to the store. Returns (cached, model_seconds)."""

    def release(self) -> None: ...


def _free_gpu():
    gc.collect()
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].cuda.empty_cache()
        except Exception:
            pass


class RecordingPairCaller:
    """Real VLM through RecordingJudge (cache + store). The model loads on the
    first miss and is dropped by release()."""

    def __init__(self, recording_judge, menu: str = "AB", layout: str = "question-first"):
        self.rec, self.menu, self.layout = recording_judge, menu, layout

    def compare(self, first, second, source, priority):
        d = self.rec.compare(first["path"], second["path"], self.rec.scale.text,
                             self.menu == "ABCD", 1.0, first["folio_id"], second["folio_id"],
                             self.layout, priority=priority, source=source)
        return bool(d.cached), float(d.seconds or 0.0)

    def bind(self, run_id: int):
        self.rec.run_id = run_id

    def release(self):
        self.rec._judge = None
        _free_gpu()


class RecordingScreener:
    def __init__(self, recording_screen):
        self.rec = recording_screen

    def screen(self, photo):
        before = self.rec.misses
        t0 = awake_seconds()
        self.rec.logits(photo["path"], photo["folio_id"])
        miss = self.rec.misses > before
        return (not miss), (awake_seconds() - t0 if miss else 0.0)

    def bind(self, run_id: int):
        self.rec.run_id = run_id

    def release(self):
        self.rec._judge = None
        _free_gpu()


# -- the loop ------------------------------------------------------------------------------

class Runner:
    def __init__(self, store: Store, campaign_id: str, caller: PairCaller,
                 screener: Optional[Screener] = None, heartbeat: Optional[Path] = None,
                 poll_seconds: float = 1.0, heartbeat_seconds: float = 10.0,
                 log=print, origin: str = "cli"):
        self.store, self.campaign_id = store, campaign_id
        self.caller, self.screener = caller, screener
        self.heartbeat = heartbeat or heartbeat_path(store, campaign_id)
        self.poll_seconds, self.heartbeat_seconds = poll_seconds, heartbeat_seconds
        self.log, self.origin = log, origin
        self.state = "starting"
        self.phase = "starting"
        self.last_fit = None
        self.best_gain = None
        self.session = {"pair_calls": 0, "screen_calls": 0, "cache_hits": 0, "model_seconds": 0.0}

    # -- helpers --------------------------------------------------------------------------

    def _event(self, event: str, **detail):
        self.store.conn.execute(
            "INSERT INTO run_events (campaign_id, run_id, created_at, event, detail_json) VALUES (?,?,?,?,?)",
            (self.campaign_id, getattr(self, "run_id", None), _now(), event,
             json.dumps(detail, default=float)))
        self.store.conn.commit()

    def _beat(self, force: bool = False):
        now = time.time()
        if not force and now - getattr(self, "_last_beat", 0) < self.heartbeat_seconds:
            return
        self._last_beat = now
        use = usage(self.store, self.spec)
        el = now - self.t0
        calls = self.session["pair_calls"] + self.session["screen_calls"]
        rate = calls / el * 3600 if el > 0 else 0.0
        eta = None
        if self.spec.max_calls and rate > 0:
            eta = max(self.spec.max_calls - use["pair_calls"], 0) / rate * 3600
        beat = {
            "campaign_id": self.campaign_id, "pid": os.getpid(), "run_id": self.run_id,
            "state": self.state, "phase": self.phase, "updated_at": _now(),
            "usage": use, "session": self.session, "calls_per_hour": round(rate, 1),
            "eta_seconds": None if eta is None else round(eta),
            "mean_se": None if self.last_fit is None else float(self.last_fit.scores.se.mean()),
            "best_gain": self.best_gain,
            "budget": {"max_calls": self.spec.max_calls, "max_gpu_hours": self.spec.max_gpu_hours},
        }
        tmp = self.heartbeat.with_suffix(".tmp")
        tmp.write_text(json.dumps(beat, indent=2, default=float))
        # On Windows the replace fails while any process (a status reader, antivirus,
        # the indexer) has the heartbeat open. The heartbeat is advisory and rewritten
        # every beat, so retry briefly and otherwise skip this one; never stop the run.
        for delay in (0.05, 0.1, 0.25, 0.5, 1.0):
            try:
                os.replace(tmp, self.heartbeat)
                return
            except PermissionError:
                time.sleep(delay)
        self.log(f"heartbeat not updated ({self.heartbeat.name} is held open by another process); will retry next beat")

    def _poll_control(self):
        rows = self.store.conn.execute(
            "SELECT control_id, command, args_json FROM control WHERE campaign_id=? AND control_id>? "
            "ORDER BY control_id", (self.campaign_id, self.last_control)).fetchall()
        for r in rows:
            self.last_control = r["control_id"]
            cmd, args = r["command"], json.loads(r["args_json"] or "{}")
            prev = self.state
            if cmd == "pause" and self.state in ("running", "draining"):
                self.state = "paused"
                if args.get("release_gpu"):
                    self.caller.release()
                    if self.screener:
                        self.screener.release()
            elif cmd == "resume" and self.state == "paused":
                self.state = "running"
            elif cmd == "stop":
                self.state = "stopping"
            elif cmd == "drain" and self.state in ("running", "paused"):
                self.state = "draining"
            self._event("control", command=cmd, args=args, control_id=r["control_id"],
                        state_before=prev, state_after=self.state)
            self.log(f"[control] {cmd} -> {self.state}")
            self._beat(force=True)

    def _comparisons(self) -> pd.DataFrame:
        return pinned_comparisons(self.store, self.spec, set(self.photo_by_sha))

    def _visible(self) -> dict:
        if not self.spec.screen_prompt_id:
            return {}
        sc = self.store.screens(prompt_id=self.spec.screen_prompt_id)
        if sc.empty:
            return {}
        sc = sc[(sc.judge_id == self.spec.judge_id)
                & (sc.max_pixels.fillna(-1) == (self.spec.max_pixels or -1))]
        return sc.groupby("photo_sha256").p_yes.max().to_dict()

    # -- batches -----------------------------------------------------------------------------

    def _next_batch(self) -> tuple[deque, Optional[str]]:
        s = self.spec
        use = usage(self.store, s)
        if s.max_gpu_hours is not None and use["gpu_hours"] >= s.max_gpu_hours:
            return deque(), "budget_gpu_hours"

        # 1. screens first: unscreened photos
        if self.screener is not None and s.screen_prompt_id:
            seen = set(self._visible())
            todo = [p for sha, p in self.photo_by_sha.items() if sha not in seen]
            if todo:
                self.phase = "screening"
                return deque(("screen", p) for p in todo[: s.batch_size]), None

        if s.max_calls is not None and use["pair_calls"] >= s.max_calls:
            return deque(), "budget_calls"
        room = s.batch_size if s.max_calls is None else min(s.batch_size, s.max_calls - use["pair_calls"])

        c = self._comparisons()
        images = list(self.photo_by_sha)
        n_calls = len(c)
        rng_seed = (s.rng_seed * 1_000_003 + n_calls) % (2 ** 31)
        if len(images) < 2:
            return deque(), "too_few_photos"

        # 2. bootstrap: a random 3-regular expander over all photos (connected, no bridges)
        if c.empty:
            from .design import random_regular
            rng = random.Random(rng_seed)
            ids = images[:]
            rng.shuffle(ids)
            if len(ids) % 2:
                ids = ids[:-1]           # the odd one out is topped up by the planner later
            if len(ids) >= 4:
                edges = random_regular(len(ids), 3, rng)
                self.phase = "bootstrap"
                q = deque()
                for i, j in edges:
                    a, b = (ids[i], ids[j]) if rng.random() < 0.5 else (ids[j], ids[i])
                    q.append(("pair", a, b, "bootstrap", 0.0))
                self._event("batch", phase="bootstrap", picks=len(q))
                return q, None

        # 3. refit and plan
        pol = {s.prompt_id: s.polarity}
        pf = {sha: {p["folio_id"]} for sha, p in self.photo_by_sha.items()}
        res = fit(c, pol, pf, tau=s.tau) if not c.empty else None
        self.last_fit = res
        if res is not None and s.target_mean_se is not None:
            if float(res.scores.se.mean()) <= s.target_mean_se and len(res.scores) == len(images):
                return deque(), "target_mean_se"
        vis = self._visible()
        weight = {sha: max(float(vis.get(sha, 1.0)), s.screen_floor) for sha in images} if vis else None
        cell = {sha: p["cell"] for sha, p in self.photo_by_sha.items() if p.get("cell") is not None}
        warm = {sha: p["warm"] for sha, p in self.photo_by_sha.items() if p.get("warm") is not None}
        st = state_from_fit(res, images, judged_pairs(c), tau=s.tau, warm=warm or None,
                            cell=cell or None, weight=weight)
        cfg = SchedulerConfig(**{**s.scheduler, "batch_size": room})
        plan = plan_batch(st, cfg, rng_seed=rng_seed)
        self.best_gain = plan.best_gain
        forced = plan.stats.get("bridge", 0) + plan.stats.get("bootstrap", 0)
        if not plan.picks:
            return deque(), "no_candidates"
        if plan.best_gain < s.min_gain and not forced:
            return deque(), "converged"
        self.phase = "repair" if forced else "adaptive"
        self._event("batch", phase=self.phase, picks=len(plan.picks), best_gain=plan.best_gain,
                    comparisons=n_calls, mean_se=None if res is None else float(res.scores.se.mean()),
                    components=None if res is None else len(res.components),
                    **{k: v for k, v in plan.stats.items() if isinstance(v, (int, float))})
        return deque(("pair", p.first, p.second, p.source, p.priority) for p in plan.picks), None

    def _do(self, item):
        if item[0] == "screen":
            cached, secs = self.screener.screen(item[1])
            self.session["screen_calls"] += 0 if cached else 1
        else:
            _, a, b, source, prio = item
            cached, secs = self.caller.compare(self.photo_by_sha[a], self.photo_by_sha[b], source, prio)
            self.session["pair_calls"] += 0 if cached else 1
        self.session["cache_hits"] += int(cached)
        self.session["model_seconds"] += secs

    def _final_fit(self):
        c = self._comparisons()
        if c.empty:
            return None
        pf = {sha: {p["folio_id"]} for sha, p in self.photo_by_sha.items()}
        res = fit(c, {self.spec.prompt_id: self.spec.polarity}, pf, tau=self.spec.tau)
        from types import SimpleNamespace

        from .fit import save_fit
        fit_id = save_fit(self.store, SimpleNamespace(name=self.spec.scale), res,
                          {"campaign_id": self.campaign_id})
        self.last_fit = res
        return fit_id, res

    # -- main ----------------------------------------------------------------------------------

    def run(self) -> str:
        self.spec = load_spec(self.store, self.campaign_id)
        if self.spec is None:
            raise LookupError(f"no campaign {self.campaign_id!r}; create it first")
        photos = campaign_photos(self.store, self.campaign_id)
        if photos.empty:
            raise LookupError(f"campaign {self.campaign_id!r} has no photos")
        other = active_runner(self.store, self.campaign_id)
        if other is not None:
            raise AlreadyRunning(f"campaign {self.campaign_id!r} is already running in process {other}; "
                                 f"use campaign-control to pause/stop it")
        # one entry per photo: the first folio carries it (shared photos are tied in the fit)
        self.photo_by_sha = {}
        for r in photos.to_dict("records"):
            self.photo_by_sha.setdefault(r["photo_sha256"], r)
        self.run_id = self.store.start_run("scheduler", asdict(self.spec), note=self.campaign_id)
        for adapter in (self.caller, self.screener):
            if adapter is not None and hasattr(adapter, "bind"):
                adapter.bind(self.run_id)          # calls are recorded under this campaign run
        row =self.store.conn.execute("SELECT max(control_id) AS m FROM control WHERE campaign_id=?",
                                      (self.campaign_id,)).fetchone()
        self.last_control = int(row["m"] or 0)     # commands sent before this start are history
        self.t0 = time.time()
        self.state = "running"
        self._event("started", pid=os.getpid(), photos=len(self.photo_by_sha), origin=self.origin,
                    usage=usage(self.store, self.spec))
        self.log(f"campaign {self.campaign_id}: {len(self.photo_by_sha)} photos, "
                 f"{self.spec.prompt_id} via {self.spec.judge_id}; Ctrl-C is safe")
        queue: deque = deque()
        reason = None
        try:
            while True:
                self._poll_control()
                if self.state == "stopping":
                    reason = "stop"
                    break
                if self.state == "paused":
                    self._beat()
                    time.sleep(self.poll_seconds)
                    continue
                if not queue:
                    if self.state == "draining":
                        reason = "drain"
                        break
                    queue, reason = self._next_batch()
                    self._beat(force=True)
                    if reason:
                        break
                self._do(queue.popleft())
                self._beat()
        except KeyboardInterrupt:
            reason = "interrupted"
        except Exception as e:
            reason = "error"
            self._event("error", error=repr(e))
            raise
        finally:
            if reason not in (None, "error", "interrupted"):
                out = self._final_fit()
                if out:
                    fit_id, res = out
                    self._event("final_fit", fit_id=fit_id, images=len(res.scores),
                                mean_se=float(res.scores.se.mean()), components=len(res.components))
            self.state = "stopped"
            self.phase = reason or "stopped"
            self._event("stopped", reason=reason, session=self.session,
                        usage=usage(self.store, self.spec))
            self._beat(force=True)
            self.log(f"stopped: {reason}  ({self.session['pair_calls']} pair calls, "
                     f"{self.session['screen_calls']} screens, {self.session['cache_hits']} cached)")
        return reason
