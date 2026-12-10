"""`doctor`: check this machine and recommend a hardware profile. Offline: it
downloads nothing and loads no model.

Checks: Python and torch, CUDA and the GPU (name, compute capability, total and
currently free VRAM), 4-bit support (bitsandbytes), free disk at the model
cache, and which profiles' weights are already cached. The recommendation is
the largest profile whose VRAM class fits; validated profiles are preferred,
untested ones are listed as options.
"""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys
from pathlib import Path

from .campaign import PROFILES

# approximate download sizes (safetensors at fp16; 4-bit profiles quantize at load,
# so they download the same files)
DOWNLOAD_GB = {"Qwen/Qwen2.5-VL-3B-Instruct": 7.5, "Qwen/Qwen2.5-VL-7B-Instruct": 15.5,
               "Qwen/Qwen2.5-VL-32B-Instruct": 66.0}
HEADROOM_GB = 0.5            # a "12 GB" card reports ~11.99 GiB


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _cache():
    try:
        from huggingface_hub import constants, scan_cache_dir
        cache = Path(constants.HF_HUB_CACHE)
        cached = {r.repo_id: r.size_on_disk / 2 ** 30 for r in scan_cache_dir().repos}
        return cache, cached, None
    except Exception as e:  # no cache yet, or an older huggingface_hub
        return None, {}, str(e)


def diagnose() -> dict:
    checks: list[dict] = []

    def check(name, ok, detail, level="error"):
        checks.append({"check": name, "ok": bool(ok), "level": "ok" if ok else level, "detail": detail})

    py = sys.version.split()[0]
    check("python", sys.version_info >= (3, 11), f"Python {py} on {platform.system()} {platform.release()}")

    gpu = None
    try:
        import torch
        cuda = torch.cuda.is_available()
        check("torch", True, f"torch {torch.__version__}, built for CUDA {torch.version.cuda or 'none (CPU-only build)'}")
        check("cuda", cuda, "CUDA GPU available" if cuda else
              "no CUDA GPU visible to torch: install the NVIDIA driver, or a CUDA build of torch")
        if cuda:
            p = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
            gpu = {"name": p.name, "compute_capability": f"{p.major}.{p.minor}",
                   "vram_total_gb": round(total / 2 ** 30, 1), "vram_free_gb": round(free / 2 ** 30, 1),
                   "count": torch.cuda.device_count()}
            check("gpu", True, f"{p.name}, compute {p.major}.{p.minor}, {gpu['vram_total_gb']} GB "
                               f"({gpu['vram_free_gb']} GB free now)")
            used = gpu["vram_total_gb"] - gpu["vram_free_gb"]
            if used > 2.5:
                check("gpu_in_use", False, f"{used:.1f} GB of VRAM is already in use by other programs; "
                                           f"close them before a run if the model doesn't fit", level="warning")
    except Exception as e:
        check("torch", False, f"torch failed to import: {e}")

    bnb = _has("bitsandbytes")
    check("bitsandbytes", bnb, "4-bit loading available" if bnb else
          "bitsandbytes missing: 4-bit profiles (small, standard, standard-fast, xl) won't load",
          level="error")
    check("transformers", _has("transformers"), "transformers installed" if _has("transformers") else
          "transformers missing")

    cache, cached, cache_err = _cache()
    free_disk = None
    if cache is not None:
        probe = cache if cache.exists() else cache.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free_disk = shutil.disk_usage(probe).free / 2 ** 30
        check("disk", free_disk > 20, f"{free_disk:.0f} GB free at the model cache ({cache})",
              level="warning")
    else:
        check("model_cache", False, f"couldn't read the Hugging Face cache: {cache_err}", level="warning")

    rows = []
    vram = gpu["vram_total_gb"] if gpu else 0.0
    for name, p in PROFILES.items():
        need_bnb = p["load_in_4bit"]
        fits = gpu is not None and vram + HEADROOM_GB >= p["vram_gb"] and (bnb or not need_bnb)
        dl = DOWNLOAD_GB.get(p["model"])
        is_cached = cached.get(p["model"], 0) > 0.8 * (dl or 0)
        reason = ("fits" if fits else
                  "no CUDA GPU" if gpu is None else
                  "needs bitsandbytes" if need_bnb and not bnb else
                  f"needs ~{p['vram_gb']} GB VRAM")
        rows.append({"profile": name, "model": p["model"], "weights": "4-bit" if need_bnb else "fp16",
                     "max_pixels": p["max_pixels"], "vram_class_gb": p["vram_gb"], "status": p["status"],
                     "fits": fits, "why": reason, "download_gb": dl, "cached": is_cached,
                     "disk_ok": is_cached or free_disk is None or (dl or 0) < free_disk - 5})

    fitting = [r for r in rows if r["fits"]]
    validated = [r for r in fitting if r["status"] == "validated"]
    pick = (max(validated, key=lambda r: r["vram_class_gb"]) if validated else
            max(fitting, key=lambda r: r["vram_class_gb"]) if fitting else None)
    larger = [r["profile"] for r in fitting if pick and r["vram_class_gb"] > pick["vram_class_gb"]]
    rec = None
    if pick:
        rec = {"profile": pick["profile"], "status": pick["status"],
               "note": (f"validated; weights {'already cached' if pick['cached'] else f'~{pick['download_gb']} GB to download on first use'}"
                        if pick["status"] == "validated" else
                        "no validated profile fits; this one is untested, run selftest before relying on it"),
               "untested_larger_options": larger}
    ok = all(c["ok"] or c["level"] != "error" for c in checks) and pick is not None
    return {"ok": ok, "gpu": gpu, "checks": checks, "profiles": rows, "recommendation": rec}


def report(d: dict) -> str:
    sym = {"ok": "ok  ", "warning": "WARN", "error": "FAIL"}
    lines = [f"[{sym[c['level']]}] {c['check']:13s} {c['detail']}" for c in d["checks"]]
    lines.append("\nprofiles:")
    for r in d["profiles"]:
        lines.append(f"  {r['profile']:14s} {r['model']:30s} {r['weights']:5s} ~{r['vram_class_gb']:>2} GB  "
                     f"{r['status']:9s} {'FITS' if r['fits'] else r['why']:22s} "
                     f"{'cached' if r['cached'] else f'download ~{r['download_gb']} GB'}")
    rec = d["recommendation"]
    if rec:
        lines.append(f"\nrecommended: profile = \"{rec['profile']}\"  ({rec['note']})")
        if rec["untested_larger_options"]:
            lines.append(f"  larger profiles that fit but are untested: {', '.join(rec['untested_larger_options'])}"
                         f" (run selftest with --profile first)")
    else:
        lines.append("\nno profile fits this machine (see FAIL lines above)")
    return "\n".join(lines)
