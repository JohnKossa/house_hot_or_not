"""Checks for hotornot.analysis against a known truth. Run: python tests/analysis_check.py (no GPU)

Truth: 3 regions (effects -1, 0, +1) x 4 neighborhoods x 10 parcels, plus a
6-photo "island" neighborhood compared only within itself. Two neighborhoods
in region R0 have the SAME true effect (merge candidates should find them).
Judged with the reverse-keyed condition prompt (polarity -1) so direction
handling is exercised end to end.
"""

import contextlib
import io
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hotornot import analysis as A  # noqa: E402
from hotornot.campaign import init_campaign, new_campaign, store_for  # noqa: E402
from hotornot.probe_cli import main as cli  # noqa: E402
from hotornot.runtime import campaign_photos, load_spec  # noqa: E402


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        ok.failed += 1


ok.failed = 0
quiet = lambda *a, **k: None


def spearman(a, b):
    return pd.Series(list(a)).rank().corr(pd.Series(list(b)).rank())


def build(tmp: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    region_eff = {"R0": -1.0, "R1": 0.0, "R2": 1.0}
    nb_eff = {}
    for r in region_eff:
        effs = [0.3, 0.3, -1.0, 1.2] if r == "R0" else list(rng.normal(0, 0.7, 4))
        for k, e in enumerate(effs):
            nb_eff[(r, f"{r}n{k}")] = e
    rows = []
    pid = 0
    for (r, nb), e in nb_eff.items():
        for _ in range(10):
            rows.append({"parcel_id": f"P{pid:04d}", "region": r, "neighborhood": nb,
                         "truth": region_eff[r] + e + rng.normal(0, 0.5)})
            pid += 1
    for _ in range(6):
        rows.append({"parcel_id": f"P{pid:04d}", "region": "R9", "neighborhood": "island",
                     "truth": rng.normal(0, 1)})
        pid += 1
    truth = pd.DataFrame(rows)
    truth["random"] = rng.choice(["x", "y", "z", "w"], len(truth))

    d = tmp / f"s{seed}" / "an"
    new_campaign(d)
    for k, r in enumerate(truth.itertuples()):
        Image.new("RGB", (16, 16), (k % 256, (k * 7) % 256, (k * 13) % 256)).save(d / "photos" / f"{r.parcel_id}.jpg")
    t = (d / "campaign.toml").read_text().replace('screen  = "visible"', 'screen  = ""')
    (d / "campaign.toml").write_text(t)
    init_campaign(d, log=quiet)
    store = store_for(d)
    spec = load_spec(store, "an")
    cp = campaign_photos(store, "an").set_index("folio_id")
    tv = truth.set_index("parcel_id").truth
    main = truth[truth.neighborhood != "island"].parcel_id.tolist()
    isl = truth[truth.neighborhood == "island"].parcel_id.tolist()
    rnd = random.Random(seed)
    pairs = set()
    for a in main:
        for _ in range(5):
            b = rnd.choice(main)
            if a != b:
                pairs.add((a, b) if rnd.random() < 0.5 else (b, a))
    pairs |= {(a, b) for i, a in enumerate(isl) for b in isl[i + 1:]}
    run = store.start_run("import", {"synthetic": True}, note="analysis_check")
    for a, b in pairs:
        dval = 0.6 + spec.polarity * 1.5 * (tv[a] - tv[b]) + rng.normal(0, 0.7)
        store.add_model_comparison(
            run_id=run, scale=spec.scale, prompt_id=spec.prompt_id, folio_first=a, folio_second=b,
            photo_first=cp.loc[a, "photo_sha256"], photo_second=cp.loc[b, "photo_sha256"],
            judge_id=spec.judge_id, layout=spec.layout, max_pixels=spec.max_pixels, menu=spec.menu,
            logits={"first": 20 + dval / 2, "second": 20 - dval / 2}, seconds=0.0, source="random")
    gfile = d / "groups.csv"
    truth.drop(columns=["truth"]).to_csv(gfile, index=False)
    return d, store, truth, nb_eff, region_eff, gfile


def twin_pvalue(mc: pd.DataFrame):
    """p for the R0n0 / R0n1 pair, or None when another neighborhood sits between them."""
    pair = mc[mc[["neighborhood_lower", "neighborhood_higher"]].apply(set, axis=1) == {"R0n0", "R0n1"}]
    return float(pair.p.iloc[0]) if len(pair) else None


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        d, store, truth, nb_eff, region_eff, gfile = build(Path(t))
        cd = A.CampaignData(store, "an")
        groups = A.load_groups(store, ["region", "neighborhood", "random"], gfile)
        gs = groups.set_index("folio_id")
        tv = truth.set_index("parcel_id").truth

        print("fit direction")
        s = cd.scores.assign(folio=cd.scores.photo_sha256.map(cd.folio_of))
        main_s = s[~s.folio.isin(truth[truth.neighborhood == "island"].parcel_id)]
        rho = spearman(main_s.score, main_s.folio.map(tv))
        ok(rho > 0.85, f"scores track truth in the construct direction despite polarity -1 (Spearman {rho:+.3f})")

        print("1. groups")
        g = A.group_summary(cd, gs["neighborhood"], "neighborhood")
        tab = pd.DataFrame(g["table"])
        tm = {nb: region_eff[r] + e for (r, nb), e in nb_eff.items()}
        m = tab[tab.neighborhood != "island"]
        rho_nb = spearman(m.mean_score, m.neighborhood.map(tm))
        ok(rho_nb > 0.85, f"neighborhood means track truth (Spearman {rho_nb:+.3f})")
        ok((tab.se > 0).all(), "every group has a posterior SE")
        isl = tab[tab.neighborhood == "island"].iloc[0]
        ok(bool(isl.disconnected) and int(isl.cross_group_comparisons) == 0, "island neighborhood flagged disconnected")
        ok(int(m.disconnected.sum()) == 0, "linked neighborhoods not flagged")

        print("2. head-to-head")
        h = pd.DataFrame(A.head_to_head(cd, gs["region"], "region")["table"])
        r02 = h[(h.region_a == "R0") & (h.region_b == "R2")].iloc[0]
        ok(r02.p_a_better < 0.3, f"R0 houses judged better than R2 houses only {r02.p_a_better:.2f} of the time")
        ok(not ((h.region_a == "R9") | (h.region_b == "R9")).any(), "no head-to-head for the unlinked island")

        print("3. compare-groupings")
        cg = pd.DataFrame(A.compare_groupings(cd, groups, ["neighborhood", "region", "random"])["table"]).set_index("grouping")
        ok(cg.loc["neighborhood", "omega2"] > cg.loc["region", "omega2"] > 0.2,
           f"omega2 neighborhood {cg.loc['neighborhood', 'omega2']:.2f} > region {cg.loc['region', 'omega2']:.2f}")
        ok(abs(cg.loc["random", "omega2"]) < 0.05, f"random grouping explains ~0 ({cg.loc['random', 'omega2']:+.3f})")

        print("4. merge-candidates")
        mc = pd.DataFrame(A.merge_candidates(cd, groups, "neighborhood", within="region")["table"])
        # calibration: R0n0 and R0n1 have the same TRUE effect; across independent
        # draws the population test should reject at p < 0.05 about 5% of the time
        twin_p = [twin_pvalue(mc)]
        for seed in range(1, 20):
            d2, st2, *_ , gf2 = build(Path(t), seed)
            mc2 = pd.DataFrame(A.merge_candidates(A.CampaignData(st2, "an"),
                                                  A.load_groups(st2, ["region", "neighborhood"], gf2),
                                                  "neighborhood", within="region")["table"])
            twin_p.append(twin_pvalue(mc2))
        twin_p = [x for x in twin_p if x is not None]
        rej = np.mean(np.array(twin_p) < 0.05)
        ok(len(twin_p) >= 15 and rej <= 0.2,
           f"equal-truth twins: rejected in {rej:.0%} of {len(twin_p)} draws at p < 0.05 (nominal 5%); "
           f"median p {np.median(twin_p):.2f}")
        r0 = mc[mc.region == "R0"]
        ok(r0.p.min() < 0.01, f"clearly different R0 neighbors distinguishable (min p {r0.p.min():.1e})")

        print("5. hierarchy")
        hy = A.hierarchy(cd, groups, ["region", "neighborhood"])
        reg = pd.DataFrame(hy["tables"]["region"])
        main_reg = reg[reg.region != "R9"].sort_values("effect")
        ok(main_reg.region.tolist() == ["R0", "R1", "R2"], f"region order {main_reg.region.tolist()}")
        nb = pd.DataFrame(hy["tables"]["neighborhood"])
        nbm = nb[nb.neighborhood != "island"]
        rho_h = spearman(nbm.effect, nbm.neighborhood.map(tm))
        ok(rho_h > 0.85, f"neighborhood effects (region + own) track truth (Spearman {rho_h:+.3f})")
        par = pd.DataFrame(hy["table"])
        par = par[~par.folio_id.isin(truth[truth.neighborhood == "island"].parcel_id)]
        rho_p = spearman(par.score, par.folio_id.map(tv))
        ok(rho_p > 0.85, f"parcel scores track truth (Spearman {rho_p:+.3f})")
        sh = hy["variance_shares"]
        ok(abs(sum(sh.values()) - 1) < 1e-9 and sh["region"] > 0.1,
           "variance shares " + ", ".join(f"{k} {v:.2f}" for k, v in sh.items()))

        print("6. CLI + JSON")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = cli(["analyze", "groups", str(d), "--by", "neighborhood", "--groups-file", str(gfile), "--json"])
        out = json.loads(buf.getvalue())
        ok(rc == 0 and out["ok"] and out["groups"] == 13, f"analyze groups --json parses, 13 groups ({out.get('groups')})")
        ok(all(Path(p).exists() for p in out["outputs"]), "CSV and JSON written to outputs/")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = cli(["analyze", "groups", str(d), "--by", "nope", "--groups-file", str(gfile), "--json"])
        err = json.loads(buf.getvalue())
        ok(rc == 2 and not err["ok"] and "available" in err["error"], "unknown column -> JSON error listing columns")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cli(["analyze", "hierarchy", str(d), "--levels", "region,neighborhood", "--groups-file", str(gfile)])
        ok(rc == 0 and (d / "outputs" / "analysis_hierarchy_region-neighborhood_neighborhood.csv").exists(),
           "analyze hierarchy writes per-level CSVs")

    print("\nall checks passed" if not ok.failed else f"\n{ok.failed} check(s) FAILED")
    return 1 if ok.failed else 0


if __name__ == "__main__":
    sys.exit(main())
