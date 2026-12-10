# house_hot_or_not

Pairwise ("Hot or Not") house-quality ranking from front photos, judged by a
local VLM (Qwen2.5-VL). Design and roadmap: [SPEC.md](SPEC.md).

**Using the program to rank your own photos?** Start with the
**[User guide](USERGUIDE.md)**. It covers installing, the setup wizard,
running campaigns and reading the results. The rest of this README is for
developers.

## Install

Self-contained: the model scorer lives in `hotornot/scorer.py` (originally from
the `decision_cv_model` project, copied unchanged). `pyproject.toml` pins the
CUDA build of torch.

```powershell
cd ~\dev\house_hot_or_not
uv sync
```

## Step 0: can the model tell two images apart?

`hotornot/pair_judge.py` puts both photos into one prompt as separate images
("Image A:" <img>, "Image B:" <img>) and scores the answer letters
A / B (optionally C = both, D = neither) from the logits, in one forward pass.

`hotornot/probe.py` asks every pair **in both orders** and reports:

| column | meaning |
|---|---|
| `p_a` | debiased P(answer = house a): mean over the two orders |
| `swap_gap` | how much P(a) changes when a moves from slot A to slot B. ~0 = tracks the house |
| `first_bias` | mean P(slot A) − mean P(slot B); > 0 favors whichever image is shown first |
| `order_flip` | the top answer changed when the order was swapped |
| `correct*` | vs. the `expected` column (a / b / both / neither) |

### Ad hoc

```powershell
uv run python -m hotornot.probe_cli one --a 10000007 --b 10000008 -q "Which house is red?" --both-neither
```

`--a` / `--b` take a FolioID (looked up in `../decision_cv_model/data/front_photos`)
or a path to an image. Use `--both-neither` for questions where both or neither
house may qualify; otherwise the model is forced to pick one.

### Labeled batch (objective traits)

Research workflow (needs the research data in `..\decision_cv_model\data`, not
part of the program): build pairs from a crosscheck file, using only folios
where CAMA and the single-image classifier agree:

```powershell
uv run python -m hotornot.probe_cli make-pairs `
  --crosscheck ..\decision_cv_model\data\stories_crosscheck_results.csv `
  --positive "2 stories" --negative "1 story" `
  -q "Which house has two stories?" --n 50 --controls 20 `
  --out data\pairs_stories.csv

uv run python -m hotornot.probe_cli run --pairs data\pairs_stories.csv `
  --out data\results_stories_4way.csv --both-neither

uv run python -m hotornot.probe_cli run --pairs data\pairs_stories.csv `
  --out data\results_stories_2way.csv
```

70 pairs × 2 orders ≈ 140 calls ≈ 2–3 minutes. Runs append as they go and
resume if interrupted. Re-print a summary with
`uv run python -m hotornot.probe_cli summarize data\results_stories_4way.csv`.

Other crosscheck files work the same way, e.g. `roofcover_crosscheck_results.csv`
with `--positive "Metal" --negative "Asphalt / Composition"` and
`-q "Which house has a metal roof?"`. If a label is misspelled, `make-pairs`
prints the available values.

### What "passes"

- informative pairs (`a`/`b`): accuracy near the single-image classifier's
  accuracy on the same trait, in **both** orders (`acc_a_first ≈ acc_b_first`)
- `mean_swap_gap` small (say < 0.1) and `order_flip_rate` near 0
- controls (`both`/`neither`): with the two-way menu there's no right answer,
  so their `mean_first_bias` is the cleanest read of pure position bias. With
  `--both-neither` they should mostly land on C / D.

## Pilot (scales + store)

Scales live in `scales.toml`; data paths and column names in `hotornot.toml`
(currently pointed at decision_cv_model's 1,000-folio building sample).

```powershell
uv run python -m hotornot.probe_cli seed           # load the extract into data\hotornot.sqlite
uv run python -m hotornot.probe_cli pilot-pairs    # data\pilot_pairs.csv (195 pairs)
uv run python -m hotornot.probe_cli run --scale quality   --pairs data\pilot_pairs.csv
uv run python -m hotornot.probe_cli run --scale condition --pairs data\pilot_pairs.csv
```

Every model call is stored in `data\hotornot.sqlite` with raw logits; repeats
are answered from the store, so re-running or re-summarizing is free. Results
CSVs (`data\results_pilot_pairs_<scale>.csv`) are a convenience copy.

```python
from hotornot.store import Store
s = Store("data/hotornot.sqlite")
cmp  = s.comparisons(scale="condition", temperature=1.0)   # p_first re-derived from logits
seed = s.seed()                                            # latest seed snapshot
cmp.merge(seed, left_on="folio_first", right_on="folio_id")  # stratify any way you like
```

## First experiment: connected design (condition.v2)

```powershell
uv run python -m hotornot.probe_cli design --n 500 --k 8          # data\design_n500_k8.csv (already generated)
uv run python -m hotornot.probe_cli run-design --scale condition --design data\design_n500_k8.csv
uv run python -m hotornot.probe_cli fit condition --sources bootstrap,random,swap --split-half --disagreements 20
```

Predictions to compare against are in SPEC.md, finding 10 (written before the run).

## Photo screens (second pass on the disagreement list)

The first disagreement review showed the "photo looks WORSE than CAMA" side was
mostly unusable photos (house hidden by vegetation or deep shade), not real
condition calls. A *screen* is a single-image yes/no question registered in
`scales.toml` under `[screens.*]` (e.g. `visible`), answered by the same model
and cached in the store, so re-screening is free.

```powershell
# disagreements that skip unusable photos: flagged rows are kept in the CSV
# (flagged=True) but don't count toward N, so the list extends to the next
# most confident disagreements until 20 clean ones remain
uv run python -m hotornot.probe_cli fit condition --sources bootstrap,random,swap `
  --disagreements 20 --screen visible

# ad hoc: screen specific folios, or every folio in a CSV
uv run python -m hotornot.probe_cli screen visible --folios 10000007 10000008
uv run python -m hotornot.probe_cli screen visible --csv data\disagreements_condition.v2.csv
```

## Campaigns (the runtime)

A campaign is one folder: photos named by parcel id, an optional CAMA extract,
a `campaign.toml`, and its own append-only `store.sqlite`. The run loop picks
each next comparison itself (`hotornot/schedule.py`) and can be paused,
stopped, killed and restarted without losing more than the call in flight.

```powershell
uv run python -m hotornot.probe_cli campaign-new campaigns\my_county       # template + photos\ folder
# copy photos in as <parcel id>.jpg, edit campaign.toml (profile, scale, optional seed.csv + columns)
uv run python -m hotornot.probe_cli campaign-init campaigns\my_county      # validate, sample, register
uv run python -m hotornot.probe_cli campaign-run campaigns\my_county --max-calls 4000

# from another terminal
uv run python -m hotornot.probe_cli campaign-status  campaigns\my_county
uv run python -m hotornot.probe_cli campaign-scores  campaigns\my_county   # every parcel's score -> outputs\scores_*.csv
uv run python -m hotornot.probe_cli campaign-control campaigns\my_county pause --release-gpu
uv run python -m hotornot.probe_cli campaign-control campaigns\my_county resume
uv run python -m hotornot.probe_cli campaign-control campaigns\my_county stop    # final fit, then exit
```

To reuse judgments already made with the same judge, prompt and resolution
(e.g. the 500-photo design run), import them; they inform the fit and the
planner but don't count against the call budget:

```powershell
uv run python -m hotornot.probe_cli campaign-import campaigns\my_county --from data\hotornot.sqlite
```

`campaign-init` writes `outputs\init_report.txt` and `outputs\photo_issues.csv`
(bad names, unreadable files, second photos per parcel, the same image on
several parcels, parcels missing from the extract). Without a `seed` file the
campaign runs photos-only. The judge, prompt, layout and resolution are pinned
at init: changing the profile later is refused (start a new campaign).
Checks: `tests/schedule_check.py`, `tests/runtime_check.py`, `tests/campaign_check.py`,
`tests/analysis_check.py` (no GPU).

### Analysis (no GPU)

Group a campaign's comparisons by any column joined on parcel id: from the
campaign's CAMA extract, or a CSV you supply (`parcel_id` + any columns), so
photos-only campaigns can group too. Scores read in the scale's construct
direction (higher = better). Each run writes CSV + JSON to `outputs\`.

```powershell
$c = "campaigns\my_county"
uv run python -m hotornot.probe_cli analyze groups            $c --by neighborhood
uv run python -m hotornot.probe_cli analyze hierarchy         $c --levels region,neighborhood
uv run python -m hotornot.probe_cli analyze head-to-head      $c --by style --min-n 5
uv run python -m hotornot.probe_cli analyze compare-groupings $c --by neighborhood,style,region
uv run python -m hotornot.probe_cli analyze merge-candidates  $c --by neighborhood --within region
# any of these with --groups-file my_groups.csv, and/or --json
```

| tool | what it gives |
|---|---|
| `groups` | mean score per group; `se` = measurement error of these houses' mean, `se_population` adds sampling of houses within the group; cross-group links; flags for groups joined only by a bridge or not at all (not comparable) |
| `hierarchy` | refit of the raw comparisons as level effects + parcel deviation, variance components by EM; thin groups borrow strength from their parent |
| `head-to-head` | per pair of groups: how often a house from one was judged better, cross-group comparisons only, first-slot bias removed |
| `compare-groupings` | share of score variance each grouping explains (eta², omega², omega² / score reliability) |
| `merge-candidates` | adjacent groups whose population means can't be told apart (calibrated: ~5% false rejections at p < 0.05 in `tests/analysis_check.py`) |

Every campaign command and `analyze` take `--json`: stdout is then one JSON
document (`{"ok": true, ...}` or `{"ok": false, "error": ...}`, exit code 2),
and human-readable logs go to stderr.

### MCP server (for an in-house LLM)

`hotornot.mcp_server` exposes campaigns to any MCP-capable assistant over
stdio on the same machine; nothing listens on the network. It only sees the
campaign folders directly under `--root`, addressed by folder name.

```powershell
uv run python -m hotornot.mcp_server --root campaigns                # read + control tools
uv run python -m hotornot.mcp_server --root campaigns --allow-start  # + init / start_run / import
```

| group | tools | default |
|---|---|---|
| read (no GPU, no writes) | `list_campaigns`, `campaign_status`, `get_scores`, `get_disagreements`, `analyze` | on |
| control | `pause` (optionally releasing the GPU), `resume`, `stop`, `drain` | on |
| start | `init_campaign`, `start_run` (background run; refuses if one is active), `import_judgments` | `--allow-start` |

Typical client config (adjust paths):

```json
{
  "mcpServers": {
    "hotornot": {
      "command": "uv",
      "args": ["run", "--directory", "C:\path\to\house_hot_or_not",
               "python", "-m", "hotornot.mcp_server", "--root", "C:\path\to\campaigns"]
    }
  }
}
```

A campaign can only be run by one process at a time: `campaign-run`, the app
and `start_run` all refuse while another live process holds it.
Check: `tests/mcp_check.py` (no GPU; includes a real stdio round trip).

### Doctor and selftest

```powershell
uv run python -m hotornot.probe_cli doctor          # offline: GPU, VRAM, 4-bit, disk, cached weights -> profile
uv run python -m hotornot.probe_cli selftest --profile standard   # ~5 min on GPU
```

`selftest` runs a small check set in both orders and passes when, per gated
group: known-answer pairs are right in both orders (>= 0.90), answers rarely
flip with the order (<= 0.10), the mean swap gap is < 0.10, and, on the
ranking prompt, same-label control pairs show no first-slot preference
(|bias| <= 0.15). On the trait questions that bias is reported but not gated:
a pair with no right answer only shows how that wording breaks ties. The verdict
separates a setup problem (wrong answers everywhere) from an ordering
preference (right answers that depend on which photo is shown first).
Results stay in `~/.hotornot/selftest/`.

The check set is built from picked candidates with neutral names and all
metadata stripped (no EXIF, GPS or capture date; no parcel ids):

```powershell
uv run python -m hotornot.probe_cli checkset-build --candidates data\checkset_candidates.csv `
  --out hotornot\checkset --version checkset.v1      # --ungated condition while picks are provisional
```

The bundled set lives in `hotornot\checkset\` once the final picks are in;
until then pass `--checkset FOLDER`. Check: `tests/selftest_check.py` (no GPU).

### Desktop app (setup wizard + dashboard)

```powershell
uv run python -m hotornot.webapp            # opens the app in your browser; keep the window open
```

A local web page served on 127.0.0.1 only: no network port is opened to the
outside, and the page and API need the one-time key in the launch link (so
other web pages in the same browser can't call it). It never sends anything
anywhere; the only network use is a model download you start yourself.

- **New campaign** walks through: photo folder (named by parcel id) with a quick
  check; optional CAMA extract with column guessing, a coded-grade order, and
  validation; this computer's GPU and a model size; weights download and the
  self-test; question, visibility check, sample and run limit with a time
  estimate; review and create.
- **Campaign dashboard**: live state and progress, start / pause (optionally
  freeing the GPU) / resume / finish batch / stop, top and bottom rankings,
  **Download all scores (CSV)** (same file as `campaign-scores`),
  grouping analyses on CAMA columns, recent activity and the setup report.
- **This computer**: the `doctor` report.

Runs keep going when the app is closed (they are separate processes). The app,
the CLI and the MCP server share one service layer (`hotornot/service.py`).
Check: `tests/webapp_check.py` (no GPU, no network).
