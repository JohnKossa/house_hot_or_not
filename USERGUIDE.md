# User guide

This program ranks houses from their front photos. It shows a vision model on
your own computer two photos at a time and asks one plain question, such as
*"Which house looks more run-down right now?"*. From thousands of these
side-by-side judgments it builds a score for every house. You can then sort
houses by that score, compare neighborhoods, or find parcels where the photo
and your records disagree.

Everything runs on your computer. Your photos, parcel data and results never
leave it, and the program sends nothing back to anyone.

> **Work in progress.** The method is still being validated. Treat the scores
> as a review aid that points you at parcels worth a second look, not as a
> valuation input.

## Contents

1. [What you need](#1-what-you-need)
2. [Installing](#2-installing)
3. [Preparing your photos](#3-preparing-your-photos)
4. [Preparing your CAMA extract (optional)](#4-preparing-your-cama-extract-optional)
5. [Starting the app](#5-starting-the-app)
6. [Creating a campaign: the setup wizard](#6-creating-a-campaign-the-setup-wizard)
7. [Running, pausing and stopping](#7-running-pausing-and-stopping)
8. [Reading the results](#8-reading-the-results)
9. [Comparing groups and neighborhoods](#9-comparing-groups-and-neighborhoods)
10. [Getting results out](#10-getting-results-out)
11. [Troubleshooting](#11-troubleshooting)
12. [For IT staff and power users](#12-for-it-staff-and-power-users)
13. [Glossary](#13-glossary)

---

## 1. What you need

| | Minimum | Notes |
|---|---|---|
| Computer | Windows 10 or 11 | |
| Graphics card | NVIDIA with 12 GB of memory (for example an RTX 3060 12 GB) | The recommended model needs about 8 GB while it runs. An 8 GB card can run a smaller, untested model. |
| Disk space | About 25 GB free | About 15.5 GB for the model, plus your campaign data |
| Internet | Once, to download the model | After that the program works offline |
| Photos | One front photo per parcel, named by parcel ID | See [section 3](#3-preparing-your-photos) |
| CAMA extract | Optional | A CSV with grade and year built improves results. See [section 4](#4-preparing-your-cama-extract-optional) |

The app's **This computer** page checks your machine and tells you which model
size fits. See [section 5](#5-starting-the-app).

## 2. Installing

> A one-click Windows installer is planned. Until it ships, installing takes a
> few commands. Ask your IT staff to follow these steps once.

1. Install the NVIDIA graphics driver (any current version) and
   [uv](https://docs.astral.sh/uv/), the Python package manager.
2. Put the `house_hot_or_not` folder somewhere permanent, for example
   `C:\hotornot\house_hot_or_not`.
3. Open PowerShell in that folder and run:

   ```powershell
   uv sync
   ```

   This installs Python, the graphics-card libraries and the program. It takes
   a few minutes the first time.
4. Check the installation:

   ```powershell
   uv run python -m hotornot.probe_cli doctor
   ```

   Every line should read `ok`, and the last line names the recommended model
   size.

## 3. Preparing your photos

Put your photos in one folder, **one photo per parcel, with the file named by
the parcel ID**:

```
C:\photos\front\
    10000007.jpg
    10000008.jpg
    10000009.jpg
    ...
```

- **Formats:** `.jpg`, `.jpeg` or `.png`.
- **Names:** letters, digits, dots, dashes and underscores only. The name
  without the extension must match the parcel ID in your CAMA extract exactly.
- **One photo per parcel.** If a parcel has two files (say `123.jpg` and
  `123.png`), the first one is used and the other is reported.
- **Front photos work best:** the house facing the camera, from the street.
  Street-view images and drive-by photos taken by your staff both work. The
  program hasn't been tested much on street-view imagery yet, so give the
  first results a careful look.
- **Photos stay where they are.** The program reads them in place and never
  copies, moves or changes them.

You don't need to clean up the folder first. The app checks it and lists
anything it skips: files that aren't photos, names that don't look like parcel
IDs, unreadable images, a second photo for the same parcel, and the same image
used for several parcels (as with duplex halves). Images shared between parcels
are kept and scored once.

## 4. Preparing your CAMA extract (optional)

Without an extract, the program ranks your photos against each other.
**With** one, it does two more things:

- It compares mostly **similar houses** (same quality grade, built in the same
  decade). That makes better use of each comparison.
- It can list parcels where **the photo disagrees with your records** and group
  results by any column you include (neighborhood, style, region, …).

The extract is a CSV with one row per parcel. Your column names don't matter;
the wizard asks which column is which.

| Information | Needed? | Example column |
|---|---|---|
| Parcel ID (must match the photo names) | Required | `FolioID`, `PARCEL_ID` |
| Quality grade | Recommended | `quality_grade` (numbers, or codes such as A–E) |
| Year built | Recommended | `year_built` |
| Effective year built, or effective age | Recommended | `effective_year_built` |
| Neighborhood | Optional | `neighborhood_code` |
| Anything else to group by later | Optional | `style`, `region`, `stories` |

If your grades are codes rather than numbers, the wizard asks you to put them
in order, worst to best.

You can start without an extract and add one later. Comparisons already made
are kept and reused.

## 5. Starting the app

In PowerShell, in the `house_hot_or_not` folder:

```powershell
uv run python -m hotornot.webapp
```

Your browser opens the app. **Keep the PowerShell window open while you use
it.** Closing that window closes the app, but any campaign that's running
**keeps running**, and you can open the app again later to check on it.

The app runs only on your computer and can't be reached from other machines.
The browser address includes a one-time key. If you open the address without
that key, the app asks you to use the link from the PowerShell window.

The app has three pages:

- **Campaigns:** your campaigns, each with its status and progress.
- **New campaign:** the setup wizard.
- **This computer:** your graphics card, which model sizes fit, and what's
  already downloaded.

## 6. Creating a campaign: the setup wizard

A **campaign** is one set of photos ranked on one question, for example "all
single-family homes, condition". Click **New campaign** and work through the
six steps. You can go back to any step before creating the campaign.

### Step 1: Photos

1. Give the campaign a name, such as `county-condition-2026`. It becomes a
   folder name, so use letters, digits and dashes.
2. Choose your photo folder: paste the path, or click **Browse…**.
3. Click **Check photos**. The app counts the photos, shows example parcel IDs
   and lists any problems.

### Step 2: CAMA extract

Choose **Photos only**, or **Use my CAMA extract**. If you use one:

1. Choose the CSV file and click **Read columns**.
2. Check the column the app guessed for each item. Change any that are wrong.
3. Tick any other columns you want to group by later (style, region, …).
4. Click **Check the extract**. It reports how many rows it read, how many of
   your photos have a matching row, and the grade counts.

### Step 3: This computer

The app shows what your computer can run and preselects the recommended model
size. Use the one marked **validated** unless you have a reason not to.

The model size is **fixed for the whole campaign**, because a different model
is a different judge and its scores aren't comparable. To try another size,
create a second campaign.

### Step 4: Model check

- **Model weights.** If the model isn't downloaded yet, click
  **Download now** (about 15.5 GB for the recommended size, once). This is the
  only time the program goes online. If you skip it, the download happens when
  the campaign first runs.
- **Self-test (optional, about 5 minutes).** The self-test runs a few known
  photo pairs in both orders. It checks two things: that everything is set up
  correctly, and that the model doesn't prefer whichever photo is shown first.
  The result is one of:
  - **PASS:** you're ready.
  - **FAIL (setup):** the model gets wrong answers everywhere. The model files
    are probably damaged, or the wrong model is installed. See
    [Troubleshooting](#11-troubleshooting).
  - **FAIL (ordering preference):** the answers are right but change with the
    order the photos are shown in. Rankings would be biased; use the validated
    model size.

  A note under one of the yes/no questions ("ties … lean to one photo") is
  informational and doesn't affect rankings. If your version doesn't include
  the self-test photos, this step says so and you can skip it.

### Step 5: What to measure

- **Question:**
  - **condition:** *"Which house looks more run-down right now?"* Upkeep and
    repair.
  - **quality:** *"Which house looks like it was built with better materials
    and more care?"* Construction quality.
  - **vibes:** *"Which house would you rather live in?"* Overall appeal.
- **Check each photo for visibility first** (recommended). This adds about one
  second per photo. Photos where trees or shade hide the house then count for
  less.
- **Which photos:** all of them, or a sample. A sample of a few hundred is a
  good first run. With a CAMA extract, the sample is spread across grades.
- **How long to run:** a number of graphics-card hours, a number of
  comparisons, or until the rankings stop improving.

The estimate at the bottom shows about how long the run will take. As a guide,
each photo needs about 8 comparisons. On the recommended model one comparison
takes about 2.4 seconds, so 1,000 photos take about 4,000 comparisons, roughly
2.7 hours.

### Step 6: Review

Check the summary and click **Create campaign**. The app checks every photo
(large folders take a few minutes) and shows a short setup report. Then click
**Start the run now**, or **Open the campaign** to start it later.

## 7. Running, pausing and stopping

Open a campaign from the **Campaigns** page. Its page updates every few
seconds and shows:

- **comparisons** made so far (and imported ones, if any), against your limit;
- **GPU hours used** and **comparisons / hour**;
- **average uncertainty (SE)**, which goes down as the run continues;
- **time left**, an estimate;
- **phase**: what the run is doing now.

| Phase | What it means |
|---|---|
| checking photos | the visibility check, one photo at a time |
| first comparisons | a first round that links every photo to a few others |
| choosing comparisons | the main phase: it picks the comparisons that teach it the most |
| linking photos | it's adding comparisons to connect weakly linked photos |
| *limit reached / stopped improving / stopped by you* | the run has ended |

**Buttons:**

| Button | What it does |
|---|---|
| **Start run / Continue run** | Starts the run in the background. The model takes about a minute to load. |
| **Pause** | Pauses after the comparison in progress. The model stays loaded so it can resume quickly. |
| **Pause & free GPU** | Pauses and unloads the model, so the graphics card is free for other work. Resuming reloads it. |
| **Resume** | Continues a paused run. |
| **Finish batch & stop** | Finishes the current batch of comparisons, saves, and stops. |
| **Stop** | Stops after the comparison in progress and saves. |

**Nothing is lost when a run stops.** Every comparison is saved the moment it
is made, so stopping, closing the app, a crash, a power cut or a restart loses
at most the single comparison in progress. **Continue run** picks up where the
run left off.

A campaign can only run once at a time. If you try to start it while it's
already running, the app says so.

## 8. Reading the results

The **Rankings** panel shows the top and bottom ten parcels.

- **score:** where the house falls on the campaign's question.
  **Higher is better**: better condition, better quality, or more appealing,
  depending on the question. Even for the "run-down" question, the program
  flips the direction so that higher always means better.
- **± SE:** how uncertain the score is. Two houses whose scores are closer than
  about two SEs can't reliably be told apart. More comparisons shrink the SE.
- **comparisons:** how many times this photo was judged.

Things to keep in mind:

- **Scores are relative.** They place houses against each other within this
  campaign. They aren't dollar values, grades or ages, and they can't be
  compared across campaigns that used different photos or a different model.
- **Disconnected photos aren't comparable.** If some photos were only ever
  compared among themselves, their scores aren't on the same scale as the
  rest. The program adds linking comparisons as it runs, and analyses flag
  groups that aren't linked yet.
- **The photo is the evidence.** Trees, shade, construction, an odd angle or
  an old photo can all mislead the model. Look at the photo before acting on a
  score.

## 9. Comparing groups and neighborhoods

With a CAMA extract, the **Groups and neighborhoods** panel on a campaign's
page re-uses the comparisons already made. It needs no extra graphics-card
time.

| Choice | What you get |
|---|---|
| **Average score per group** | Each group's average score and its uncertainty, ranked. Flags groups that aren't yet linked to the rest. |
| **Nested ranking** | For example region, then neighborhood within region. Small groups borrow strength from their parent, so a neighborhood with few photos isn't over-trusted. |
| **Group vs group** | For every pair of groups, how often a house from one was judged better than a house from the other. |
| **Which grouping explains the most** | How much of the variation in scores each grouping explains. Useful when choosing between neighborhood maps, or between style and neighborhood. |
| **Neighboring groups that can't be told apart** | Pairs of groups whose averages are statistically the same, which makes them candidates for merging. |

Pick a choice and one or two columns, then click **Run**. The columns come from
your extract, including any extra columns you ticked in the wizard.

Photos-only campaigns can be grouped too, with a CSV of parcel IDs and groups,
using the command line `analyze` command (see
[section 12](#12-for-it-staff-and-power-users)).

## 10. Getting results out

### Every parcel's score: Download all scores (CSV)

On a campaign's page, click **Download all scores (CSV)** in the Rankings
panel. The file goes to your browser's downloads folder and opens in Excel. It
has one row per parcel in the campaign, best first. You can download it at any
time, including while a run is going; it reflects every comparison made so
far.

| Column | Meaning |
|---|---|
| `parcel_id` | The parcel (the photo's file name) |
| `rank` | 1 = best on the campaign's question. Only parcels with status *ranked* get a rank. |
| `percentile` | 100 = best. Among ranked parcels only. |
| `score` | Position on the question, higher = better. Relative to this campaign only. |
| `se` | Uncertainty of the score. Two scores closer than about 2 × SE can't reliably be told apart. |
| `n_comparisons` | How many times this photo was judged |
| `status` | **ranked**: comparable with the rest. **not comparable yet**: only compared with a separate group of photos so far; the run adds linking comparisons. **not compared yet**: no comparisons yet. |
| `visible_p` | Only if the visibility check ran: how clearly the house shows in the photo (0 to 1). Low values deserve a look at the photo. |
| `grade`, `year_built`, `effective_age`, `neighborhood`, … | Only with a CAMA extract: your own columns, for sorting and filtering in Excel |
| `photo_file` | The photo's full path, so you can open the photo behind any score |

Parcels that share one photo (duplex halves, for example) share its score.

From the command line, the same file:

```powershell
uv run python -m hotornot.probe_cli campaign-scores campaigns\my_county
```

This writes it to the campaign's `outputs` folder, or wherever `--out` says.

### Other results

- **In the app:** the campaign page also shows the top and bottom ten, the
  group analyses, and where the campaign's files are kept (its `outputs`
  folder).
- **Analysis tables as CSV:** the command line `analyze` command writes a CSV
  and a JSON file to the campaign's `outputs` folder.
- **Photos that disagree with your records** (CAMA campaigns): available
  through the in-house assistant connection (`get_disagreements`).

Each campaign is one folder, by default under `house_hot_or_not\campaigns\`.
It holds the settings (`campaign.toml`), every comparison (`store.sqlite`), and
reports (`outputs\`). Back up the folder to back up the campaign.

## 11. Troubleshooting

| What you see | What to do |
|---|---|
| **This computer** shows `FAIL` on *cuda* or *gpu* | The graphics card isn't visible to the program. Install or update the NVIDIA driver and restart. |
| `WARN` *already in use by other programs* | Another program is using graphics-card memory. Close it, or use **Pause & free GPU** on any running campaign. |
| No model size fits | The card has less than about 8 GB of memory. |
| Self-test: **FAIL (setup)** | Re-download the model: on the command line, `uv run python -m hotornot.probe_cli fetch-weights --profile standard`. Then run the self-test again. |
| Self-test: **FAIL (ordering preference)** on an untested size | Use the validated **standard** size. |
| *"campaign … is already running"* | The campaign is already running, perhaps started from another window. Open its page to pause or stop it. |
| Status says *not running (last run was interrupted)* | The last run ended without saving its final state (closed window, crash, power cut). Nothing is lost: click **Continue run**. |
| Many photos skipped at setup | Open `outputs\photo_issues.csv` in the campaign folder to see each file and the reason. |
| *"Open the app from the link shown when it started"* | Use the address printed in the PowerShell window; it includes the one-time key. |
| Scores look wrong for some houses | Look at those photos: trees, shade, construction or an old photo are the usual causes. Turn on the visibility check for new campaigns. |

## 12. For IT staff and power users

Everything the app does is also available from the command line, and to an
in-house AI assistant.

**Command line.** Run from the `house_hot_or_not` folder. Every command takes
`--json` for scripting.

```powershell
uv run python -m hotornot.probe_cli doctor
uv run python -m hotornot.probe_cli selftest --profile standard
uv run python -m hotornot.probe_cli fetch-weights --profile standard
uv run python -m hotornot.probe_cli campaign-new  campaigns\my_county
uv run python -m hotornot.probe_cli campaign-init campaigns\my_county
uv run python -m hotornot.probe_cli campaign-run  campaigns\my_county --hours 4
uv run python -m hotornot.probe_cli campaign-status  campaigns\my_county
uv run python -m hotornot.probe_cli campaign-scores  campaigns\my_county --out scores.csv
uv run python -m hotornot.probe_cli campaign-control campaigns\my_county pause --release-gpu
uv run python -m hotornot.probe_cli campaign-import  campaigns\new --from campaigns\old\store.sqlite
uv run python -m hotornot.probe_cli analyze groups campaigns\my_county --by neighborhood
uv run python -m hotornot.probe_cli analyze groups campaigns\my_county --by area --groups-file areas.csv
```

`campaign-import` reuses comparisons from another campaign that used the same
model, question and settings (photos are matched by content). Imported
comparisons don't count against the new campaign's limit.

**In-house AI assistant (MCP).** An assistant that supports the Model Context
Protocol can read and steer campaigns. It runs locally and nothing listens on
the network.

```powershell
uv run python -m hotornot.mcp_server --root campaigns                # read + pause/resume/stop
uv run python -m hotornot.mcp_server --root campaigns --allow-start  # also create, start and import
```

By default the assistant can list campaigns, read status, scores and
disagreements, run analyses, check the computer, and pause, resume or stop
runs. Starting runs, which uses graphics-card time, needs `--allow-start`. The
assistant can only see campaign folders under `--root`. Example client
configuration is in the [README](README.md#mcp-server-for-an-in-house-llm).

**Model sizes.** These are set at campaign creation and can't be changed
afterwards.

| Size | Model | Graphics card | Status |
|---|---|---|---|
| small | Qwen2.5-VL 3B, 4-bit | ~8 GB | untested |
| standard | Qwen2.5-VL 7B, 4-bit | ~12 GB | **validated** |
| standard-fast | Qwen2.5-VL 7B, 4-bit, lower image resolution | ~12 GB | untested |
| large | Qwen2.5-VL 7B, full precision | ~24 GB | untested |
| xl | Qwen2.5-VL 32B, 4-bit | ~24 GB+ | untested |

Run the self-test before relying on an untested size.

## 13. Glossary

| Term | Meaning |
|---|---|
| **Campaign** | One set of photos ranked on one question with one model. One folder on disk. |
| **Comparison** | One side-by-side judgment of two photos. |
| **Score** | A house's position on the campaign's question, fitted from all its comparisons. Higher is better. |
| **SE (standard error)** | How uncertain a score is. Smaller is more certain. |
| **Model size / profile** | Which vision model judges the photos, sized to your graphics card. |
| **Visibility check** | A quick yes/no check that the house is clearly visible in its photo. |
| **Self-test** | A short check that the setup is right and the model has no first-photo preference. |
| **CAMA extract** | A CSV from your appraisal system with one row per parcel. |
| **Disconnected** | Photos only compared among themselves. Their scores aren't on the same scale as the rest. |
