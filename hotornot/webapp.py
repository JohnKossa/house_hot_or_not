"""Local web app: setup wizard + campaign dashboard, in the office's own browser.

    python -m hotornot.webapp [--root campaigns] [--port 8765] [--no-browser]

Serves on 127.0.0.1 only and opens the default browser. Security for a local
server that any web page in the same browser could try to reach:
  - every API call needs the per-launch token the launcher put in the URL
    (a page on another site can't read it), and
  - only Host headers 127.0.0.1:<port> / localhost:<port> are accepted, which
    defeats DNS-rebinding.
Nothing is sent anywhere: the only network access is a model-weights download
the user starts from the wizard.

Long operations (photo setup, weights download, selftest) run as background
jobs the page polls. The selftest and the campaign runs are separate processes,
so this app never holds the GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path
from typing import Callable, Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from . import service as S

REPO = Path(__file__).resolve().parents[1]
INDEX = Path(__file__).resolve().parent / "web" / "index.html"
PHOTO_EXT = {".jpg", ".jpeg", ".png"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# -- background jobs -------------------------------------------------------------------

class Job:
    def __init__(self, kind: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.state = "running"
        self.lines: list[str] = []
        self.result = None
        self.error: Optional[str] = None
        self.started = time.time()
        self.finished: Optional[float] = None

    def log(self, *parts):
        msg = " ".join(str(p) for p in parts)
        for line in msg.splitlines() or [""]:
            # a progress bar (tqdm: "Label:  42%|####  | 300/729 ...") updates in place
            # instead of filling the log with one line per tick
            if "%|" in line and self.lines and "%|" in self.lines[-1] \
                    and line.split(":")[0] == self.lines[-1].split(":")[0]:
                self.lines[-1] = line
            else:
                self.lines.append(line)
        del self.lines[:-400]

    def view(self) -> dict:
        return {"id": self.id, "kind": self.kind, "state": self.state, "log": self.lines[-60:],
                "result": self.result, "error": self.error,
                "seconds": round((self.finished or time.time()) - self.started, 1)}


class Jobs:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def get(self, jid: str) -> Optional[Job]:
        return self._jobs.get(jid)

    def running(self, kind: str) -> Optional[Job]:
        return next((j for j in self._jobs.values() if j.kind == kind and j.state == "running"), None)

    def start(self, kind: str, fn: Callable[[Job], object]) -> Job:
        job = Job(kind)
        with self._lock:
            self._jobs[job.id] = job

        def run():
            try:
                job.result = S.clean(fn(job))
                job.state = "done"
            except S.ServiceError as e:
                job.error, job.state = str(e), "error"
            except Exception as e:
                job.error, job.state = f"{type(e).__name__}: {e}", "error"
                job.log(traceback.format_exc())
            job.finished = time.time()

        threading.Thread(target=run, daemon=True).start()
        return job

    def start_process(self, kind: str, args: list[str], parse_json: bool = True) -> Job:
        """Run a CLI command as a separate process: its stderr becomes the job log,
        its stdout (one JSON document with --json) the result."""
        def fn(job: Job):
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            p = subprocess.Popen(args, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 stdin=subprocess.DEVNULL, creationflags=flags, text=True,
                                 encoding="utf-8", errors="replace", bufsize=1)
            out: list[str] = []
            t = threading.Thread(target=lambda: out.append(p.stdout.read()), daemon=True)
            t.start()
            for raw in p.stderr:                     # tqdm uses \r; keep the latest state per line
                job.log(raw.rstrip("\n").split("\r")[-1])
            p.wait()
            t.join()
            text = "".join(out).strip()
            if parse_json and text:
                try:
                    res = json.loads(text)
                except ValueError:
                    raise S.ServiceError(f"{kind} failed (exit {p.returncode}); see the log")
                if not res.get("ok", True) and res.get("error"):
                    raise S.ServiceError(res["error"])
                return res
            if p.returncode:
                raise S.ServiceError(f"{kind} failed (exit {p.returncode}); see the log")
            return {"exit": p.returncode}
        return self.start(kind, fn)


# -- wizard helpers -----------------------------------------------------------------------

def quick_photo_scan(path: Path, verify: int = 200) -> dict:
    """Fast look at a photo folder for the wizard: names, duplicates, non-photos,
    readability of a sample. The full check runs when the campaign is created."""
    from PIL import Image
    path = Path(path)
    if not path.is_dir():
        raise S.ServiceError(f"{path} is not a folder")
    files = [p for p in path.iterdir() if p.is_file()]
    photos = [p for p in files if p.suffix.lower() in PHOTO_EXT]
    others = [p.name for p in files if p.suffix.lower() not in PHOTO_EXT]
    bad_names = [p.name for p in photos if not ID_RE.match(p.stem.strip())]
    seen: dict = {}
    dups = []
    for p in photos:
        if p.stem in seen:
            dups.append(p.name)
        seen.setdefault(p.stem, p.name)
    unreadable = []
    for p in photos[:verify]:
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            unreadable.append(p.name)
    usable = len(photos) - len(bad_names) - len(dups)
    lengths = sorted({len(p.stem) for p in photos})
    return {"folder": str(path), "photos": len(photos), "usable_estimate": usable,
            "examples": [p.stem for p in photos[:5]], "id_lengths": lengths[:10],
            "issues": {"not_a_photo": {"count": len(others), "examples": others[:5]},
                       "bad_name": {"count": len(bad_names), "examples": bad_names[:5]},
                       "second_photo_for_parcel": {"count": len(dups), "examples": dups[:5]},
                       "unreadable_in_sample": {"count": len(unreadable), "examples": unreadable[:5],
                                                "checked": min(verify, len(photos))}},
            "ok": usable >= 4}


GUESS = {"id": r"folio|parcel|strap|\bpin\b|account|^id$",
         "grade": r"grade|quality|qual",
         "year_built": r"year.?built|yr.?blt|actual.?year|^ayb$",
         "effective_year": r"eff.*(year|yr)|^eyb$",
         "effective_age": r"eff.*age",
         "neighborhood": r"nbhd|neighbo|market.?area"}


def cama_columns(path: Path) -> dict:
    import pandas as pd
    path = Path(path)
    if not path.is_file():
        raise S.ServiceError(f"{path} is not a file")
    try:
        df = pd.read_csv(path, dtype=str, nrows=8, encoding="utf-8-sig")
    except Exception as e:
        raise S.ServiceError(f"couldn't read {path.name} as CSV: {e}")
    cols = list(df.columns)
    guesses = {}
    for key, pat in GUESS.items():
        hit = next((c for c in cols if re.search(pat, c, re.I)), None)
        if hit and hit not in guesses.values():
            guesses[key] = hit
    return {"file": str(path), "columns": cols, "guesses": guesses,
            "sample": df.head(5).fillna("").to_dict("records")}


def cama_check(path: Path, columns: dict, photos_folder: Optional[str]) -> dict:
    """Load the extract with the chosen mapping and report what it gives."""
    import pandas as pd
    from .config import DEFAULT_COLUMNS
    from .seed import load_seed
    cols = {**DEFAULT_COLUMNS, **{k: v for k, v in columns.items() if v not in (None, "")}}
    cfg = {"columns": cols, "paths": {"seed_file": Path(path), "photo_dir": Path(photos_folder or "."),
                                      "photo_manifest": None}}
    try:
        seed = load_seed(cfg, hash_photos=False)
    except (KeyError, ValueError) as e:
        msg = str(e).strip("'\"")
        if "isn't numeric" in msg:
            raw = pd.read_csv(path, dtype=str, usecols=[cols["grade"]], encoding="utf-8-sig")
            vals = sorted(raw[cols["grade"]].dropna().str.strip().unique().tolist())[:40]
            return {"ok": False, "needs_grade_order": True, "grade_values": vals,
                    "error": "The grade column holds codes, not numbers: put them in order, worst to best."}
        return {"ok": False, "error": msg}
    out = {"ok": True, "rows": int(len(seed)), "parcels": int(seed.folio_id.nunique())}
    if photos_folder and Path(photos_folder).is_dir():
        stems = {p.stem for p in Path(photos_folder).iterdir() if p.suffix.lower() in PHOTO_EXT}
        out["photos_matched"] = int(seed.folio_id.isin(stems).sum())
        out["photos_without_row"] = int(len(stems - set(seed.folio_id)))
    if seed.grade_rank.notna().any():
        out["grades"] = {f"{k:g}": int(v) for k, v in seed.grade_rank.value_counts().sort_index().items()}
    for c in ("year_built", "effective_age"):
        s = pd.to_numeric(seed[c], errors="coerce").dropna()
        if len(s):
            out[c] = {"min": float(s.min()), "median": float(s.median()), "max": float(s.max())}
    out["cells_possible"] = bool(seed.grade_rank.notna().any() and seed.year_built.notna().any())
    return out


def _toml_str(v) -> str:
    return json.dumps(str(v))           # JSON string escapes are valid TOML basic strings


def write_campaign_toml(d: Path, spec: dict) -> Path:
    """campaign.toml from the wizard's answers (absolute paths to the office's own files)."""
    cols = spec.get("columns") or {}
    lines = [
        "# Written by the setup wizard. Paths are absolute (your own folders; nothing is copied).",
        "", "[campaign]",
        f"name     = {_toml_str(spec['name'])}",
        f"photos   = {_toml_str(spec['photos'])}",
        'manifest = ""',
        f"seed     = {_toml_str(spec.get('seed') or '')}",
        f"sample   = {int(spec.get('sample') or 0)}",
        f"rng_seed = {int(spec.get('rng_seed') or 0)}",
        "", "[judge]",
        f"profile = {_toml_str(spec['profile'])}",
        f"scale   = {_toml_str(spec['scale'])}",
        f"screen  = {_toml_str(spec.get('screen') or '')}",
        'layout  = "question-first"',
        "", "[budget]",
        f"max_calls      = {int(spec.get('max_calls') or 0)}",
        f"max_gpu_hours  = {float(spec.get('max_gpu_hours') or 0)}",
        "min_gain       = 0.001",
        "target_mean_se = 0",
        "", "[scheduler]", "batch_size = 200",
    ]
    if spec.get("seed"):
        lines += ["", "[columns]"]
        for k in ("id", "neighborhood", "grade", "year_built", "effective_year", "effective_age"):
            lines.append(f"{k} = {_toml_str(cols.get(k) or '')}")
        lines.append(f"grade_order = {json.dumps(list(cols.get('grade_order') or []))}")
        lines.append(f"extra = {json.dumps(list(cols.get('extra') or []))}")
    p = d / "campaign.toml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def list_dir(path: Optional[str]) -> dict:
    """Folder browser for the wizard (browsers can't hand a page a real folder path)."""
    if not path:
        if os.name == "nt":
            import string
            drives = [f"{c}:\\" for c in string.ascii_uppercase if Path(f"{c}:\\").exists()]
            home = Path.home()
            return {"path": "", "parent": None, "dirs": [str(home)] + drives, "files": [], "photos": 0}
        path = "/"
    p = Path(path).expanduser()
    if not p.is_dir():
        raise S.ServiceError(f"{p} is not a folder")
    dirs, files, photos = [], [], 0
    try:
        for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if c.name.startswith((".", "$")):
                continue
            try:
                if c.is_dir():
                    dirs.append(c.name)
                elif c.suffix.lower() == ".csv":
                    files.append(c.name)
                elif c.suffix.lower() in PHOTO_EXT:
                    photos += 1
            except OSError:
                continue
    except PermissionError:
        raise S.ServiceError(f"no permission to read {p}")
    parent = str(p.parent) if p.parent != p else ""
    return {"path": str(p), "parent": parent, "dirs": dirs[:500], "files": files[:500], "photos": photos}


# -- app -----------------------------------------------------------------------------------

def create_app(root: Path, token: str, allowed_hosts: Optional[set] = None,
               checkset: Optional[Path] = None) -> Starlette:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = Jobs()

    def host_ok(req: Request) -> bool:
        return allowed_hosts is None or req.headers.get("host", "") in allowed_hosts

    def api(fn):
        async def handler(req: Request):
            if not host_ok(req):
                return JSONResponse({"error": "bad host"}, status_code=403)
            if not secrets.compare_digest(req.headers.get("x-hotornot-token", ""), token):
                return JSONResponse({"error": "missing or wrong token; open the app from its launch link"},
                                    status_code=401)
            try:
                body = await req.json() if req.method == "POST" else {}
            except ValueError:
                return JSONResponse({"error": "body must be JSON"}, status_code=400)
            try:
                import anyio
                out = await anyio.to_thread.run_sync(lambda: fn(req, body or {}))
                if isinstance(out, Response):
                    return out
                return JSONResponse(S.clean(out))
            except S.ServiceError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            except Exception as e:
                return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
        return handler

    async def index(req: Request):
        if not host_ok(req):
            return Response("bad host", status_code=403)
        if not secrets.compare_digest(req.query_params.get("t", ""), token):
            return HTMLResponse("<p style='font-family:sans-serif'>Open the app from the link shown when it "
                                "started (it carries a one-time key).</p>", status_code=401)
        html = INDEX.read_text(encoding="utf-8").replace("__HOTORNOT_TOKEN__", token)
        return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                                           "X-Frame-Options": "DENY"})

    name_of = lambda req: req.path_params["name"]
    q = lambda req, k, d=None: req.query_params.get(k, d)

    def bundled_checkset() -> Optional[Path]:
        from .selftest import default_checkset
        return checkset if checkset else default_checkset()

    def gpu_busy() -> Optional[str]:
        for c in S.list_campaigns(root)["campaigns"]:
            if c.get("running"):
                return c["campaign"]
        return None

    # campaigns
    def r_list(req, b):
        return S.list_campaigns(root)

    def r_status(req, b):
        return S.campaign_status(root, name_of(req))

    def r_scores(req, b):
        return S.get_scores(root, name_of(req), int(q(req, "limit", 20)), int(q(req, "offset", 0)),
                            q(req, "order", "best_first"))

    def r_scores_csv(req, b):
        import io
        name = name_of(req)
        df, _ = S.export_scores(root, name)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        fname = f"scores_{name}_{time.strftime('%Y%m%d')}.csv"
        return Response(("\ufeff" + buf.getvalue()).encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"',
                                 "Cache-Control": "no-store"})

    def r_columns(req, b):
        return S.group_columns(root, name_of(req))

    def r_analyze(req, b):
        return S.analyze(root, name_of(req), b.get("tool", ""), b.get("by"), b.get("levels"), b.get("within"),
                         None, int(b.get("min_n", 1)), float(b.get("p_min", 0.2)), int(b.get("max_rows", 200)))

    def r_control(req, b):
        return S.control(root, name_of(req), b.get("command", ""), "app", bool(b.get("release_gpu")))

    def r_start(req, b):
        mc = b.get("max_calls")
        mh = b.get("max_gpu_hours")
        return S.start_run(root, name_of(req), int(mc) if mc else None, float(mh) if mh else None)

    # machine
    def r_doctor(req, b):
        from .doctor import diagnose
        return diagnose()

    def r_settings(req, b):
        from .campaign import PROFILES
        return {"root": str(root), "checkset": str(bundled_checkset()) if bundled_checkset() else None,
                "profiles": PROFILES}

    def r_scales(req, b):
        from .config import load_scales, load_screens
        sc = load_scales()
        return {"scales": [{"name": s.name, "prompt_id": s.prompt_id, "question": s.question,
                            "guidance": s.guidance, "family": s.base} for s in sc.values() if not s.is_variant],
                "screens": [{"name": s.name, "question": s.question} for s in load_screens().values()]}

    def r_fs(req, b):
        return list_dir(q(req, "path"))

    # wizard
    def r_photos(req, b):
        return quick_photo_scan(Path(b.get("path", "")))

    def r_cama_columns(req, b):
        return cama_columns(Path(b.get("path", "")))

    def r_cama_check(req, b):
        return cama_check(Path(b.get("path", "")), b.get("columns") or {}, b.get("photos"))

    def r_create(req, b):
        name = (b.get("name") or "").strip()
        d = S.campaign_dir(root, name, must_exist=False)
        if d.exists():
            raise S.ServiceError(f"a campaign named {name!r} already exists")
        for k in ("photos", "profile", "scale"):
            if not b.get(k):
                raise S.ServiceError(f"missing {k}")
        if not Path(b["photos"]).is_dir():
            raise S.ServiceError(f"photo folder {b['photos']} not found")
        if b.get("seed") and not Path(b["seed"]).is_file():
            raise S.ServiceError(f"CAMA file {b['seed']} not found")

        def work(job: Job):
            (d / "outputs").mkdir(parents=True)
            write_campaign_toml(d, {**b, "name": name})
            job.log(f"created {d}")
            job.log("checking every photo and registering the campaign (large folders take a while) ...")
            out = S.init(root, name, log=job.log)
            return {"campaign": name, **out}
        return jobs.start("create", work).view()

    def r_download(req, b):
        from .campaign import PROFILES
        prof = PROFILES.get(b.get("profile", ""))
        if not prof:
            raise S.ServiceError("unknown profile")
        if jobs.running("download"):
            raise S.ServiceError("a download is already running")
        args = [sys.executable, "-m", "hotornot.probe_cli", "fetch-weights", "--json", "--profile", b["profile"]]
        return jobs.start_process("download", args).view()

    def r_selftest(req, b):
        cs = bundled_checkset()
        if cs is None:
            raise S.ServiceError("no check set is bundled with this install")
        busy = gpu_busy()
        if busy:
            raise S.ServiceError(f"campaign {busy!r} is using the GPU; pause it first")
        if jobs.running("selftest"):
            raise S.ServiceError("a selftest is already running")
        args = [sys.executable, "-m", "hotornot.probe_cli", "selftest", "--json",
                "--profile", b.get("profile") or "standard", "--checkset", str(cs)]
        return jobs.start_process("selftest", args).view()

    def r_job(req, b):
        j = jobs.get(req.path_params["jid"])
        if not j:
            raise S.ServiceError("no such job")
        return j.view()

    routes = [
        Route("/", index),
        Route("/api/settings", api(r_settings)),
        Route("/api/campaigns", api(r_list)),
        Route("/api/campaigns/{name}", api(r_status)),
        Route("/api/campaigns/{name}/scores", api(r_scores)),
        Route("/api/campaigns/{name}/columns", api(r_columns)),
        Route("/api/campaigns/{name}/scores.csv", api(r_scores_csv)),
        Route("/api/campaigns/{name}/analyze", api(r_analyze), methods=["POST"]),
        Route("/api/campaigns/{name}/control", api(r_control), methods=["POST"]),
        Route("/api/campaigns/{name}/start", api(r_start), methods=["POST"]),
        Route("/api/doctor", api(r_doctor)),
        Route("/api/scales", api(r_scales)),
        Route("/api/fs", api(r_fs)),
        Route("/api/wizard/photos", api(r_photos), methods=["POST"]),
        Route("/api/wizard/cama-columns", api(r_cama_columns), methods=["POST"]),
        Route("/api/wizard/cama-check", api(r_cama_check), methods=["POST"]),
        Route("/api/wizard/create", api(r_create), methods=["POST"]),
        Route("/api/models/download", api(r_download), methods=["POST"]),
        Route("/api/selftest", api(r_selftest), methods=["POST"]),
        Route("/api/jobs/{jid}", api(r_job)),
    ]
    app = Starlette(routes=routes)
    app.state.jobs = jobs
    return app


def _free_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise SystemExit("no free port")


def main(argv=None) -> int:
    import uvicorn
    ap = argparse.ArgumentParser(description="House photo ranking: local setup wizard and dashboard")
    ap.add_argument("--root", type=Path, default=REPO / "campaigns", help="folder for campaign folders")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--checkset", type=Path, default=None, help="check set for selftest (default: bundled)")
    args = ap.parse_args(argv)
    port = _free_port(args.port)
    token = secrets.token_urlsafe(24)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    app = create_app(args.root, token, hosts, args.checkset)
    url = f"http://127.0.0.1:{port}/?t={token}"
    print(f"House photo ranking is running at:\n  {url}\nKeep this window open; close it to stop the app "
          f"(running campaigns keep going).", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
