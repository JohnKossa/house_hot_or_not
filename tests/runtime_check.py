"""Checks for hotornot.runtime with a simulated judge. Run: python tests/runtime_check.py

A. run to a call budget: screens first, bootstrap, adaptive batches; no repeated
   ordered pair; heartbeat and events written; final fit saved
B. pinning: a changed judge is refused; a changed budget is a new spec version
C. control from another thread: pause holds (no calls while paused), resume
   continues, stop ends the run with a final fit
D. drain: the batch in progress finishes, then the run stops
E. hard kill: a child process running the campaign is killed mid-batch
   (TerminateProcess, no cleanup); a fresh start resumes from the store and
   finishes the budget with no repeats

No GPU: SimCaller writes deterministic logits straight to the store.
"""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hotornot.runtime import (CampaignSpec, PinMismatch, Runner, create_campaign,  # noqa: E402
                              events, load_spec, save_spec, send_control, status, usage)
from hotornot.store import Store  # noqa: E402

JUDGE = "sim@test"


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        ok.failed += 1


ok.failed = 0


def _u(*parts) -> float:
    """Deterministic uniform(0,1) from strings: same in every process."""
    h = hashlib.sha256("|".join(parts).encode()).digest()
    return (int.from_bytes(h[:8], "big") + 0.5) / 2 ** 64


def _normal(*parts) -> float:
    u1, u2 = _u(*parts, "a"), _u(*parts, "b")
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


class SimCaller:
    """Deterministic, saturating, first-slot-biased judge; writes to the store."""

    def __init__(self, store, spec, delay=0.0):
        self.store, self.spec, self.delay, self.run_id = store, spec, delay, None

    def bind(self, run_id):
        self.run_id = run_id

    def compare(self, first, second, source, priority):
        s = self.spec
        a, b = first["photo_sha256"], second["photo_sha256"]
        z = 0.6 + 1.5 * (_normal(a) - _normal(b))
        d = 6 * math.tanh(z / 6) + _normal(a, b)
        if self.delay:
            time.sleep(self.delay)
        new = self.store.add_model_comparison(
            run_id=self.run_id, scale=s.scale, prompt_id=s.prompt_id,
            folio_first=first["folio_id"], folio_second=second["folio_id"],
            photo_first=a, photo_second=b, judge_id=s.judge_id, layout=s.layout,
            max_pixels=s.max_pixels, menu=s.menu, logits={"first": 20 + d / 2, "second": 20 - d / 2},
            seconds=self.delay or 0.01, source=source, priority=priority)
        return new is None, self.delay or 0.01

    def release(self):
        self.released = True


class SimScreener:
    def __init__(self, store, spec):
        self.store, self.spec, self.run_id = store, spec, None

    def bind(self, run_id):
        self.run_id = run_id

    def screen(self, photo):
        p = 0.2 if _u(photo["photo_sha256"], "vis") < 0.1 else 0.95     # ~10% hard to see
        lg = math.log(p / (1 - p))
        new = self.store.add_screen(run_id=self.run_id, prompt_id=self.spec.screen_prompt_id,
                                    folio_id=photo["folio_id"], photo_sha256=photo["photo_sha256"],
                                    judge_id=self.spec.judge_id, max_pixels=self.spec.max_pixels,
                                    logit_yes=lg, logit_no=0.0, seconds=0.01)
        return new is None, 0.01

    def release(self):
        pass


def make_campaign(tmp: Path, cid: str, n: int, **spec_kw) -> tuple[Store, CampaignSpec]:
    photo_dir = tmp / f"photos_{cid}"
    photo_dir.mkdir()
    for k in range(n):
        (photo_dir / f"P{k:04d}.jpg").write_bytes(f"{cid}-{k}".encode() * 8)
    store = Store(tmp / "store.sqlite")
    for name, ver in (("cond", 1), ("visible", 1)):
        store.register_prompt(name, ver, f"{name} question")
    spec = CampaignSpec(campaign_id=cid, scale="cond", prompt_id="cond.v1", judge_id=JUDGE,
                        screen_prompt_id=spec_kw.pop("screen_prompt_id", None), **spec_kw)
    photos = pd.DataFrame({"folio_id": [f"P{k:04d}" for k in range(n)],
                           "path": [str(photo_dir / f"P{k:04d}.jpg") for k in range(n)]})
    create_campaign(store, spec, photos)
    return store, spec


def pairs_of(store, cid):
    c = store.conn.execute(
        "SELECT photo_first, photo_second, source FROM comparisons c JOIN runs r ON c.run_id=r.run_id "
        "WHERE r.kind='scheduler' AND r.note=?", (cid,)).fetchall()
    return [(r[0], r[1]) for r in c], [r[2] for r in c]


def quiet(*a, **k):
    pass


# -- A ----------------------------------------------------------------------------------------

def check_budget(tmp):
    print("A. run to a call budget")
    store, spec = make_campaign(tmp, "A", 40, max_calls=150, batch_size=30,
                                screen_prompt_id="visible.v1")
    r = Runner(store, "A", SimCaller(store, spec), SimScreener(store, spec), log=quiet,
               heartbeat_seconds=0)
    reason = r.run()
    u = usage(store, spec)
    pairs, srcs = pairs_of(store, "A")
    ok(reason == "budget_calls", f"stopped on budget ({reason})")
    ok(u["pair_calls"] == 150 and u["screen_calls"] == 40,
       f"150 pair calls, 40 screens ({u['pair_calls']}, {u['screen_calls']})")
    ok(len(set(pairs)) == len(pairs), "no ordered pair asked twice")
    seen = set(srcs)
    ok({"bootstrap", "eig", "random", "swap"} <= seen, f"sources {sorted(seen)}")
    beat = json.loads((tmp / "A.heartbeat.json").read_text())
    ok(beat["state"] == "stopped" and beat["usage"]["pair_calls"] == 150, "heartbeat shows stopped, 150 calls")
    ev = set(events(store, "A").event)
    ok({"started", "batch", "final_fit", "stopped"} <= ev, f"events {sorted(ev)}")
    ok(store.conn.execute("SELECT count(*) FROM fits WHERE filter_json LIKE '%\"A\"%'").fetchone()[0] == 1,
       "final fit saved")
    st = status(store, "A")
    ok(st["photos"] == 40 and st["heartbeat"]["phase"] == "budget_calls", "status() reads back")
    # a restart after the budget is spent does nothing
    reason2 = Runner(store, "A", SimCaller(store, spec), SimScreener(store, spec), log=quiet).run()
    ok(reason2 == "budget_calls" and usage(store, spec)["pair_calls"] == 150, "restart at budget makes no calls")


# -- B ----------------------------------------------------------------------------------------

def check_pin(tmp):
    print("B. pinning")
    store = Store(tmp / "store.sqlite")
    spec = load_spec(store, "A")
    bad = CampaignSpec(**{**spec.__dict__, "judge_id": "other-model"})
    try:
        save_spec(store, bad)
        ok(False, "changed judge refused")
    except PinMismatch:
        ok(True, "changed judge refused")
    more = CampaignSpec(**{**spec.__dict__, "max_calls": 200})
    v = save_spec(store, more)
    ok(v == 2 and load_spec(store, "A").max_calls == 200, "budget change is spec version 2")


# -- C, D ---------------------------------------------------------------------------------------

def _thread_run(path, cid, out, delay=0.01):
    store = Store(path)
    spec = load_spec(store, cid)
    out["runner"] = Runner(store, cid, SimCaller(store, spec, delay=delay), None,
                           poll_seconds=0.02, heartbeat_seconds=0, log=quiet)
    out["reason"] = out["runner"].run()


def wait_for(fn, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return True
        time.sleep(0.02)
    return False


def check_control(tmp):
    print("C. pause / resume / stop from another thread")
    store, spec = make_campaign(tmp, "C", 40, max_calls=1000, batch_size=40)
    out = {}
    th = threading.Thread(target=_thread_run, args=(store.path, "C", out))
    th.start()
    calls = lambda: usage(store, spec)["pair_calls"]
    ok(wait_for(lambda: calls() >= 50), "running")
    send_control(store, "C", "pause", origin="test", release_gpu=True)
    ok(wait_for(lambda: out["runner"].state == "paused"), "paused")
    n0 = calls()
    time.sleep(0.5)
    ok(calls() == n0, f"no calls while paused ({n0} -> {calls()})")
    ok(getattr(out["runner"].caller, "released", False), "pause --release-gpu released the model")
    send_control(store, "C", "resume", origin="test")
    ok(wait_for(lambda: calls() > n0 + 10), "resumed")
    send_control(store, "C", "stop", origin="test")
    th.join(30)
    ok(not th.is_alive() and out.get("reason") == "stop", f"stopped ({out.get('reason')})")
    ev = events(store, "C")
    ok("final_fit" in set(ev.event), "final fit after stop")
    ok((ev.event == "control").sum() == 3, "three control events logged")


def check_drain(tmp):
    print("D. drain")
    store, spec = make_campaign(tmp, "D", 40, max_calls=1000, batch_size=40)
    out = {}
    th = threading.Thread(target=_thread_run, args=(store.path, "D", out))
    th.start()
    ok(wait_for(lambda: usage(store, spec)["pair_calls"] >= 70), "running")
    send_control(store, "D", "drain", origin="test")
    th.join(30)
    ev = events(store, "D", 500)
    planned = int(sum(json.loads(d)["picks"] for d in ev[ev.event == "batch"].detail_json))
    done = usage(store, spec)["pair_calls"]
    ok(out.get("reason") == "drain", f"stopped on drain ({out.get('reason')})")
    ok(planned == done, f"every planned pick was judged before stopping ({done}/{planned})")


# -- E ----------------------------------------------------------------------------------------------

def child(path, cid):
    store = Store(path)
    spec = load_spec(store, cid)
    Runner(store, cid, SimCaller(store, spec, delay=0.01), None, log=quiet).run()


def check_kill_resume(tmp):
    print("E. hard kill mid-batch, then resume")
    store, spec = make_campaign(tmp, "E", 60, max_calls=300, batch_size=50)
    proc = subprocess.Popen([sys.executable, __file__, "--child", str(store.path), "E"])
    calls = lambda: usage(store, spec)["pair_calls"]
    ok(wait_for(lambda: calls() >= 120, timeout=120), "child running")
    proc.kill()                                  # TerminateProcess on Windows: no cleanup runs
    proc.wait()
    n_killed = calls()
    ev = events(store, "E")
    ok("stopped" not in set(ev.event), f"killed at {n_killed} calls with no stop event")
    print(f"  info killed {n_killed % 50} calls into a batch of 50")
    reason = Runner(store, "E", SimCaller(store, spec), None, log=quiet).run()
    pairs, _ = pairs_of(store, "E")
    ok(reason == "budget_calls" and calls() == 300, f"resumed to budget ({reason}, {calls()} calls)")
    ok(len(set(pairs)) == len(pairs), "no ordered pair asked twice across the kill")
    ok((events(store, "E", 500).event == "started").sum() == 2, "two starts logged")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
        sys.exit(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:  # open sqlite handles on Windows
        tmp = Path(d)
        check_budget(tmp)
        check_pin(tmp)
        check_control(tmp)
        check_drain(tmp)
        check_kill_resume(tmp)
    print("\nall checks passed" if not ok.failed else f"\n{ok.failed} check(s) FAILED")
    sys.exit(1 if ok.failed else 0)
