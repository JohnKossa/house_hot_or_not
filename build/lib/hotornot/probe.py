"""Harness for validating two-image prompting before we trust it for ranking.

Every pair is asked in BOTH orders (a first, then b first). From the two answers:

  p_a          debiased P(answer = a): mean of P(a) over the two orders
  swap_gap     |P(a | a first) - P(a | a second)|. ~0 means the model tracks the
               house, not the slot. Large means it is answering by position or
               confusing which image is which.
  first_bias   mean P(first slot) - mean P(second slot), in [-1, 1].
               > 0 favors Image A, < 0 favors Image B.

Ground truth comes from an `expected` column: a / b / both / neither, or blank.
"Control" pairs (both houses share the trait) are where position bias shows up
most clearly, because the content gives the model no reason to prefer either.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import pandas as pd

def _default_photo_dir() -> Path:
    """[paths].photo_dir from hotornot.toml (the research setup's photo folder);
    the current folder when there is no config."""
    try:
        from .config import load_config
        d = load_config()["paths"].get("photo_dir")
        return Path(d) if d else Path(".")
    except Exception:
        return Path(".")


DEFAULT_PHOTO_DIR = _default_photo_dir()


def resolve_image(ref, photo_dir: Path = DEFAULT_PHOTO_DIR) -> Path:
    """Accept a path to an image, or a FolioID that lives in photo_dir."""
    ref = str(ref).strip()
    p = Path(ref)
    if p.suffix and p.exists():
        return p
    cand = Path(photo_dir) / f"{ref}.jpg"
    if cand.exists():
        return cand
    raise FileNotFoundError(f"No image for {ref!r} (looked for {p} and {cand})")


def _id(ref) -> str:
    p = Path(str(ref))
    return p.stem if p.suffix else str(ref)


# -- one pair, both orders -------------------------------------------------------


def swap_test(
    judge,
    a,
    b,
    question: str,
    both_neither: bool = False,
    temperature: float = 1.0,
    photo_dir: Path = DEFAULT_PHOTO_DIR,
    expected: str = "",
    layout: str = "images-first",
    single_question: Optional[str] = None,
) -> dict:
    """Ask `question` about (a, b) in both orders and return one summary row."""
    pa, pb = resolve_image(a, photo_dir), resolve_image(b, photo_dir)
    a_id, b_id = _id(a), _id(b)

    ab = judge.compare(pa, pb, question, both_neither, temperature, a_id, b_id, layout)
    ba = judge.compare(pb, pa, question, both_neither, temperature, b_id, a_id, layout)

    row = {
        "a": a_id,
        "b": b_id,
        "question": question,
        "expected": (expected or "").strip().lower(),
        "both_neither": both_neither,
        "layout": layout,
        # P(a) and P(b) in each order. "ab" = a shown as Image A.
        "p_a_ab": ab.p_first,
        "p_b_ab": ab.p_second,
        "p_a_ba": ba.p_second,
        "p_b_ba": ba.p_first,
    }
    if both_neither:
        row.update(
            p_both_ab=ab.probabilities["both"],
            p_neither_ab=ab.probabilities["neither"],
            p_both_ba=ba.probabilities["both"],
            p_neither_ba=ba.probabilities["neither"],
        )
    row.update(derive(row))
    # raw label logits, useful when probabilities saturate at 0/1
    for k, v in ab.logits.items():
        row[f"logit_{k}_ab"] = v
    for k, v in ba.logits.items():
        row[f"logit_{k}_ba"] = v
    row["seconds"] = ab.seconds + ba.seconds
    if single_question:
        # Same trait asked of each photo alone: separates "the model misreads the
        # photo" from "the model mixes up the two images".
        row["single_question"] = single_question
        row["p_yes_a"] = judge.p_yes(pa, single_question, temperature)
        row["p_yes_b"] = judge.p_yes(pb, single_question, temperature)
    return row


def derive(row: dict) -> dict:
    """Summary statistics and correctness for one swap-tested row."""
    out = {
        "p_a": (row["p_a_ab"] + row["p_a_ba"]) / 2,
        "p_b": (row["p_b_ab"] + row["p_b_ba"]) / 2,
        "swap_gap": abs(row["p_a_ab"] - row["p_a_ba"]),
        # mean P(first slot) - mean P(second slot)
        "first_bias": ((row["p_a_ab"] + row["p_b_ba"]) - (row["p_b_ab"] + row["p_a_ba"])) / 2,
    }
    keys = ["a", "b"] + (["both", "neither"] if row.get("both_neither") else [])
    if row.get("both_neither"):
        out["p_both"] = (row["p_both_ab"] + row["p_both_ba"]) / 2
        out["p_neither"] = (row["p_neither_ab"] + row["p_neither_ba"]) / 2

    def argmax(order: str) -> str:
        return max(keys, key=lambda k: row[f"p_{k}_{order}"])

    out["answer_ab"], out["answer_ba"] = argmax("ab"), argmax("ba")
    out["answer"] = max(keys, key=lambda k: out[f"p_{k}"])
    out["order_flip"] = out["answer_ab"] != out["answer_ba"]

    exp = row.get("expected") or ""
    if exp in keys:
        out["p_expected"] = out[f"p_{exp}"]
        out["correct"] = out["answer"] == exp
        out["correct_ab"] = out["answer_ab"] == exp
        out["correct_ba"] = out["answer_ba"] == exp
    else:
        # e.g. a "both"/"neither" control asked with the two-way menu:
        # no right answer, but it still measures position bias.
        out["p_expected"] = out["correct"] = out["correct_ab"] = out["correct_ba"] = None
    return out


# -- batches ----------------------------------------------------------------------


def run_pairs(
    judge,
    pairs: pd.DataFrame,
    out_csv: Path,
    both_neither: bool = False,
    temperature: float = 1.0,
    photo_dir: Path = DEFAULT_PHOTO_DIR,
    verbose: bool = True,
    layout: str = "images-first",
) -> pd.DataFrame:
    """Swap-test every row of `pairs` (columns a, b, question[, expected]).

    Appends one row per pair to `out_csv` as it goes; re-running skips pairs
    already in the file, so an interrupted run resumes where it stopped.
    """
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv, dtype={"a": str, "b": str})
        done = set(zip(prev["a"], prev["b"], prev["question"]))

    todo = [r for r in pairs.itertuples(index=False) if (str(r.a), str(r.b), r.question) not in done]
    if verbose:
        print(f"{len(pairs)} pairs, {len(pairs) - len(todo)} already done, {len(todo)} to run "
              f"(~{2 * len(todo)} model calls)")

    for i, r in enumerate(todo, 1):
        expected = getattr(r, "expected", "")
        expected = "" if pd.isna(expected) else str(expected)
        try:
            row = swap_test(judge, r.a, r.b, r.question, both_neither, temperature,
                            photo_dir, expected, layout)
        except FileNotFoundError as e:
            print(f"  skip: {e}")
            continue
        row["kind"] = getattr(r, "kind", "")
        pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        if verbose:
            mark = {True: "ok ", False: "XX ", None: "   "}[row["correct"]]
            cached = " (cached)" if row["seconds"] == 0 else ""
            print(f"  [{i}/{len(todo)}] {mark}{row['a']} vs {row['b']}  "
                  f"P(a)={row['p_a']:.3f}  gap={row['swap_gap']:.3f}  "
                  f"ans={row['answer']} exp={row['expected'] or '-'}  {row['seconds']:.1f}s{cached}")

    return pd.read_csv(out_csv, dtype={"a": str, "b": str})


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One line per expected-answer type, plus an overall line."""
    df = results.copy()
    df["expected"] = df["expected"].fillna("").replace("", "(none)")
    group_col = "expected"
    if "kind" in df.columns and df["kind"].fillna("").ne("").any():
        df["kind"] = df["kind"].fillna("").replace("", "(none)")
        group_col = "kind"

    def stats(g: pd.DataFrame) -> pd.Series:
        has_truth = g["correct"].notna()
        return pd.Series({
            "n": len(g),
            "accuracy": g.loc[has_truth, "correct"].astype(bool).mean() if has_truth.any() else None,
            "acc_a_first": g.loc[has_truth, "correct_ab"].astype(bool).mean() if has_truth.any() else None,
            "acc_b_first": g.loc[has_truth, "correct_ba"].astype(bool).mean() if has_truth.any() else None,
            "mean_p_expected": g["p_expected"].mean(),
            "mean_swap_gap": g["swap_gap"].mean(),
            "order_flip_rate": g["order_flip"].astype(bool).mean(),
            "mean_first_bias": g["first_bias"].mean(),
            "sec_per_call": g["seconds"].mean() / 2,
        })

    by_type = df.drop(columns=group_col).groupby(df[group_col]).apply(stats)
    overall = stats(df).to_frame("ALL").T
    return pd.concat([by_type, overall])


# -- building labeled pairs from decision_cv_model crosscheck results ------------


def build_pairs_from_crosscheck(
    results_csv: Path,
    positive: str,
    negative: str,
    question: str,
    n: int = 50,
    n_controls: int = 20,
    photo_dir: Path = DEFAULT_PHOTO_DIR,
    require_agreement: bool = True,
    min_prob: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Make labeled pairs from a *_crosscheck_results.csv.

    Uses folios where CAMA and the single-image classifier AGREE (bucket ==
    "agreement"), so labels are double-checked. Informative pairs put one
    `positive` house against one `negative` house, sides randomized; the
    expected answer is whichever side holds the positive house. Controls pair
    two houses of the same class: negative+negative -> "neither",
    positive+positive -> "both".
    """
    df = pd.read_csv(results_csv, dtype={"FolioID": str})
    label_col = "cama_group" if "cama_group" in df.columns else "cama"
    if require_agreement and "bucket" in df.columns:
        df = df[df["bucket"] == "agreement"]
    if min_prob and "pred_prob" in df.columns:
        df = df[df["pred_prob"] >= min_prob]
    df = df[df["FolioID"].map(lambda f: (Path(photo_dir) / f"{f}.jpg").exists())]

    pos = sorted(df.loc[df[label_col] == positive, "FolioID"].unique())
    neg = sorted(df.loc[df[label_col] == negative, "FolioID"].unique())
    if not pos or not neg:
        counts = df[label_col].value_counts().to_string()
        raise ValueError(
            f"Need both classes. positive={positive!r}: {len(pos)}, negative={negative!r}: "
            f"{len(neg)}. Available {label_col} values after filtering:\n{counts}"
        )

    rng = random.Random(seed)
    rows, seen = [], set()

    def add(a, b, exp):
        key = frozenset((a, b))
        if a == b or key in seen:
            return False
        seen.add(key)
        rows.append({"a": a, "b": b, "question": question, "expected": exp})
        return True

    tries = 0
    while sum(r["expected"] in ("a", "b") for r in rows) < n and tries < n * 50:
        tries += 1
        p, q = rng.choice(pos), rng.choice(neg)
        add(p, q, "a") if rng.random() < 0.5 else add(q, p, "b")

    n_neither = n_controls - n_controls // 2
    for pool, exp, target in ((neg, "neither", n_neither), (pos, "both", n_controls // 2)):
        made, tries = 0, 0
        while made < target and len(pool) >= 2 and tries < target * 50:
            tries += 1
            if add(*rng.sample(pool, 2), exp):
                made += 1

    out = pd.DataFrame(rows, columns=["a", "b", "question", "expected"])
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)
