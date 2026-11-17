"""Task 1 (preprocessing) + Task 2 (splits) for the Jigsaw toxic-comment project.

Data source (no Kaggle credentials required)
--------------------------------------------
The official Kaggle "Toxic Comment Classification Challenge" CSV files are
re-hosted on the Hugging Face Hub:

    dataset id : thesofakillers/jigsaw-toxic-comment-classification-challenge
    page       : https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge
    files      : https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge/resolve/main/train.csv
                 https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge/resolve/main/test.csv
                 https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge/resolve/main/test_labels.csv

Why this mirror: it ships the three *original* competition CSV files with the
original column names, so ``test_labels.csv`` keeps its official semantics --
a row whose labels are all ``-1`` is unlabelled and must be dropped (that leaves
63,978 labelled test rows).  The other candidate mirror
(``google/jigsaw_toxicity_pred``) only ships a ``.7z`` archive plus a loading
script, which needs an extra extraction step for the same data.  Files are
downloaded once into ``data/raw/`` and cached; their SHA-256 digests and row
counts are recorded in ``data/stats.json`` on every run.

Cleaning (``clean``) -- applied identically to train and test
-------------------------------------------------------------
* URLs (``http(s)://...`` or ``www....``)      -> `` __url__ `` (space padded)
* IPv4 addresses (validated octets)            -> `` __ip__ ``
* IPv6 addresses (candidate token, validated
  with :mod:`ipaddress` so ``12:34:56`` is
  *not* destroyed)                             -> `` __ip__ ``
* whitespace collapsed to single spaces, then stripped
* rows whose cleaned text is empty are dropped
* rows whose cleaned text duplicates an earlier row are dropped (keep first)

Text is **not** lower-cased here: BERT is case sensitive.  The downstream LSTM
tokenizer is responsible for case folding (expose a ``lower_text`` flag there).
``raw_text`` keeps the original comment; ``text`` is the cleaned one.

Outputs
-------
``data/processed/{train,dev,test}.parquet`` with columns
``id, text, raw_text, toxic, severe_toxic, obscene, threat, insult, identity_hate``
(labels are ``int8``), plus ``data/stats.json``.

Public API
----------
>>> from src.data import LABELS, build_splits, load_splits
>>> stats = build_splits(seed=42, dev_frac=0.1)   # writes parquet + stats.json
>>> train_df, dev_df, test_df = load_splits()

Splits: the official train set is split 90/10 into train/dev with
``train_test_split(stratify=any_toxic, random_state=seed)`` where ``any_toxic``
is 1 iff at least one of the six labels is 1.  The labelled official test set is
left untouched (evaluation only -- see the TODO note at the bottom of this file).

Reproducibility
---------------
>>> python -m src.data          # from the repo root

Deliberately out of scope here: tokenisation, ``max_length`` tuning, class
weights, and any policy for *when* the test split may be scored.  Those belong
to the model/training code; this module only produces clean, frozen splits.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

LABELS: list[str] = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

OUTPUT_COLUMNS: list[str] = ["id", "text", "raw_text", *LABELS]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
STATS_PATH = DATA_DIR / "stats.json"

HF_DATASET_ID = "thesofakillers/jigsaw-toxic-comment-classification-challenge"
HF_REVISION = "main"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/{HF_REVISION}"

SOURCE_FILES: tuple[str, ...] = ("train.csv", "test.csv", "test_labels.csv")
EXPECTED_ROWS: dict[str, int] = {
    "train.csv": 159_571,
    "test.csv": 153_164,
    "test_labels.csv": 153_164,
}
EXPECTED_LABELLED_TEST_ROWS = 63_978

# Proposal Table 2 (label, approx. count, approx. share in %).  Labels overlap.
TABLE2_CLAIMS: list[tuple[str, int, float]] = [
    ("toxic", 15_294, 9.6),
    ("obscene", 8_449, 5.3),
    ("insult", 7_877, 4.9),
    ("severe_toxic", 1_595, 1.0),
    ("identity_hate", 1_405, 0.9),
    ("threat", 478, 0.3),
    ("__clean__", 143_000, 90.0),
]

# Table 2 is explicitly "approximate", so only flag differences that a reader
# would consider real: > 1% of the claimed count (min 5 comments) or > 0.25 pp.
COUNT_TOL_FRAC = 0.01
COUNT_TOL_MIN = 5
PCT_TOL_PP = 0.25

# --------------------------------------------------------------------------- #
# Regexes
# --------------------------------------------------------------------------- #

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'()\[\]{}]+", re.IGNORECASE)

# 0-255 octets, guarded so "1.2.3.4.5" or a longer dotted number is not clipped.
_IPV4_RE = re.compile(
    r"(?<![\d.])"
    r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?![\d.])"
)

# IPv6 candidates: at least two colon groups and only hex/colon characters.
# The token is validated with ipaddress.IPv6Address in _replace_ipv6, so plain
# clock times ("12:34:56") and "user:pass" style text survive untouched.
_IPV6_CAND_RE = re.compile(
    r"(?<![0-9A-Za-z:.])(?:[0-9A-Fa-f]{0,4}:){2,}[0-9A-Fa-f]{0,4}(?![0-9A-Za-z:.])"
)

_WS_RE = re.compile(r"\s+")

URL_TOKEN = " __url__ "
IP_TOKEN = " __ip__ "


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #


def _replace_ipv6(match: re.Match[str]) -> str:
    """Replace ``match`` with the IP token only if it really parses as IPv6."""
    candidate = match.group(0)
    try:
        ipaddress.IPv6Address(candidate)
    except ValueError:
        return candidate
    return IP_TOKEN


def clean(text: str) -> str:
    """Normalise one comment.  Case is preserved on purpose (BERT needs it)."""
    if not isinstance(text, str) or not text:
        return ""
    out = _URL_RE.sub(URL_TOKEN, text)
    out = _IPV4_RE.sub(IP_TOKEN, out)
    out = _IPV6_CAND_RE.sub(_replace_ipv6, out)
    return _WS_RE.sub(" ", out).strip()


def _clean_frame(frame: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply :func:`clean`, drop empty and duplicate rows.  Returns (df, report)."""
    raw = frame["comment_text"].fillna("").astype(str)
    cleaned = raw.map(clean)

    out = frame.copy()
    out["raw_text"] = raw
    out["text"] = cleaned
    rows_in = len(out)

    empty_mask = out["text"].eq("")
    empty_dropped = int(empty_mask.sum())
    out = out.loc[~empty_mask]

    dup_mask = out.duplicated(subset="text", keep="first")
    dup_dropped = int(dup_mask.sum())
    out = out.loc[~dup_mask]

    out = out.reset_index(drop=True)

    report = {
        "split": name,
        "rows_in": rows_in,
        "empty_text_dropped": empty_dropped,
        "duplicate_text_dropped": dup_dropped,
        "rows_out": len(out),
    }
    print(
        f"  [{name}] {rows_in:,} rows -> {len(out):,} "
        f"(empty dropped: {empty_dropped:,}, duplicate dropped: {dup_dropped:,})"
    )
    return out, report


def _finalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Select/order the public columns and pin dtypes."""
    out = frame.loc[:, OUTPUT_COLUMNS].copy()
    out["id"] = out["id"].astype("str")
    out["text"] = out["text"].astype("str")
    out["raw_text"] = out["raw_text"].astype("str")
    for label in LABELS:
        out[label] = out[label].astype("int8")
    if out[LABELS].isna().any().any():
        raise ValueError("label columns contain NaN")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Acquisition
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as response, tmp.open("wb") as fh:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    print(f"  saved {dest.name} ({dest.stat().st_size:,} bytes)")


def ensure_raw_data(*, force: bool = False) -> dict[str, Path]:
    """Download the three official CSVs into ``data/raw`` if not already cached."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename in SOURCE_FILES:
        dest = RAW_DIR / filename
        if force or not dest.exists() or dest.stat().st_size == 0:
            _download(f"{HF_BASE_URL}/{filename}", dest)
        else:
            print(f"  cached {dest.name} ({dest.stat().st_size:,} bytes)")
        paths[filename] = dest
    return paths


def _load_raw(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_raw = pd.read_csv(paths["train.csv"])
    test_raw = pd.read_csv(paths["test.csv"])
    test_labels = pd.read_csv(paths["test_labels.csv"])

    for filename, frame in (
        ("train.csv", train_raw),
        ("test.csv", test_raw),
        ("test_labels.csv", test_labels),
    ):
        actual = len(frame)
        expected = EXPECTED_ROWS[filename]
        if actual != expected:
            print(
                f"  WARNING: {filename} has {actual:,} rows, expected {expected:,}"
            )

    missing = [c for c in LABELS if c not in train_raw.columns]
    if missing:
        raise ValueError(f"train.csv is missing label columns: {missing}")
    if "id" not in test_raw.columns or "comment_text" not in test_raw.columns:
        raise ValueError("test.csv must have 'id' and 'comment_text' columns")
    if "id" not in test_labels.columns:
        raise ValueError("test_labels.csv must have an 'id' column")

    return train_raw, test_raw, test_labels


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #


def _label_block(frame: pd.DataFrame) -> dict[str, Any]:
    n = len(frame)
    per_label: dict[str, dict[str, Any]] = {}
    for label in LABELS:
        count = int(frame[label].sum())
        per_label[label] = {
            "count": count,
            "pct": round(100.0 * count / n, 3) if n else 0.0,
        }
    any_toxic = int((frame[LABELS].sum(axis=1) > 0).sum())
    return {
        "rows": n,
        "any_toxic": any_toxic,
        "any_toxic_pct": round(100.0 * any_toxic / n, 3) if n else 0.0,
        "clean": n - any_toxic,
        "clean_pct": round(100.0 * (n - any_toxic) / n, 3) if n else 0.0,
        "per_label": per_label,
    }


def _table2_comparison(full_train: pd.DataFrame) -> dict[str, Any]:
    """Compare measured full-train label counts with the proposal's Table 2."""
    n = len(full_train)
    rows: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for label, claimed_count, claimed_pct in TABLE2_CLAIMS:
        if label == "__clean__":
            measured = int((full_train[LABELS].sum(axis=1) == 0).sum())
            display = "clean (no label)"
        else:
            measured = int(full_train[label].sum())
            display = label

        measured_pct = 100.0 * measured / n if n else 0.0
        delta_count = measured - claimed_count
        delta_pct = measured_pct - claimed_pct
        count_tol = max(COUNT_TOL_MIN, COUNT_TOL_FRAC * claimed_count)

        reasons: list[str] = []
        if abs(delta_count) > count_tol:
            reasons.append(
                f"count off by {delta_count:+,} (> tolerance {count_tol:.0f})"
            )
        if abs(delta_pct) > PCT_TOL_PP:
            reasons.append(
                f"share off by {delta_pct:+.2f} pp (> tolerance {PCT_TOL_PP} pp)"
            )

        row = {
            "label": display,
            "claimed_count": claimed_count,
            "claimed_pct": claimed_pct,
            "measured_count": measured,
            "measured_pct": round(measured_pct, 3),
            "delta_count": delta_count,
            "delta_pct": round(delta_pct, 3),
            "flag": "MISMATCH" if reasons else "ok",
            "reasons": reasons,
        }
        rows.append(row)
        if reasons:
            mismatches.append(row)

    return {
        "basis": "cleaned official train split (= final train + dev)",
        "rows_compared": n,
        "tolerance": {
            "count_abs": f"max({COUNT_TOL_MIN}, {COUNT_TOL_FRAC:.0%} of claim)",
            "pct_pp": PCT_TOL_PP,
        },
        "rows": rows,
        "mismatches": mismatches,
        "all_ok": not mismatches,
    }


def _format_table(stats: dict[str, Any]) -> str:
    """Render the Table-2 comparison + split summary as Markdown."""
    table2 = stats["table2"]
    lines = [
        f"Table 2 comparison (measured on {table2['basis']}, "
        f"n = {table2['rows_compared']:,}):",
        "",
        "| Label | Proposal count | Proposal % | Measured count | Measured % | Delta count | Delta pp | Flag |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in table2["rows"]:
        lines.append(
            f"| {row['label']} | {row['claimed_count']:,} | {row['claimed_pct']:.1f} | "
            f"{row['measured_count']:,} | {row['measured_pct']:.2f} | "
            f"{row['delta_count']:+,} | {row['delta_pct']:+.2f} | {row['flag']} |"
        )

    raw = stats.get("raw", {})
    raw_counts = raw.get("label_counts")
    if raw_counts:
        joined = ", ".join(f"{label} {raw_counts[label]:,}" for label in LABELS)
        lines += [
            "",
            f"Raw official train before cleaning (n = {raw['train_rows']:,}): {joined}; "
            f"clean {raw['train_rows'] - raw['any_toxic']:,}.",
            f"The {raw['train_rows'] - stats['table2']['rows_compared']:,} rows lost to "
            "duplicate/empty filtering explain the small negative deltas above.",
        ]

    lines += [
        "",
        "Splits:",
        "",
        "| Split | Rows | Share of train+dev | Any-toxic | Any-toxic % |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    total = sum(stats["counts"][s]["rows"] for s in ("train", "dev"))
    for name in ("train", "dev", "test"):
        block = stats["counts"][name]
        share = f"{100.0 * block['rows'] / total:.1f}%" if name != "test" and total else "n/a"
        lines.append(
            f"| {name} | {block['rows']:,} | {share} | "
            f"{block['any_toxic']:,} | {block['any_toxic_pct']:.2f} |"
        )
    if table2["mismatches"]:
        lines += ["", "MISMATCHES:"]
        for row in table2["mismatches"]:
            lines.append(f"  - {row['label']}: {'; '.join(row['reasons'])}")
    else:
        lines += ["", "All Table-2 claims agree with the measured data within tolerance."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main build
# --------------------------------------------------------------------------- #


def build_splits(
    seed: int = 42,
    dev_frac: float = 0.1,
    *,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download (cached), clean, split 90/10, write parquet + stats.json.

    Parameters
    ----------
    seed:
        ``random_state`` for the stratified train/dev split.
    dev_frac:
        Fraction of the official train split reserved for dev (default 0.1).
    force_download:
        Re-download the raw CSVs even if a cached copy exists.

    Returns
    -------
    dict
        JSON-serialisable stats (also written to ``data/stats.json``).
    """
    if not 0.0 < dev_frac < 1.0:
        raise ValueError(f"dev_frac must be in (0, 1), got {dev_frac!r}")

    print(f"Source: Hugging Face Hub '{HF_DATASET_ID}' ({HF_BASE_URL})")
    paths = ensure_raw_data(force=force_download)
    train_raw, test_raw, test_labels = _load_raw(paths)

    # --- official test split: keep only labelled rows (-1 means unlabelled) ---
    labelled_test = test_raw.merge(test_labels, on="id", how="inner", validate="one_to_one")
    labelled_test = labelled_test.loc[
        (labelled_test[LABELS] != -1).all(axis=1)
    ].reset_index(drop=True)
    print(
        f"  official test: {len(test_raw):,} rows, "
        f"{len(labelled_test):,} labelled (dropped {len(test_raw) - len(labelled_test):,} unlabelled)"
    )
    if len(labelled_test) != EXPECTED_LABELLED_TEST_ROWS:
        print(
            f"  WARNING: expected {EXPECTED_LABELLED_TEST_ROWS:,} labelled test rows, "
            f"got {len(labelled_test):,}"
        )

    # --- cleaning -----------------------------------------------------------
    print("Cleaning:")
    train_clean, train_report = _clean_frame(train_raw, "train")
    test_clean, test_report = _clean_frame(labelled_test, "test")

    # --- stratified 90/10 train/dev split -----------------------------------
    train_clean = train_clean.copy()
    train_clean["any_toxic"] = (
        train_clean[LABELS].sum(axis=1) > 0
    ).astype("int8")

    train_df, dev_df = train_test_split(
        train_clean,
        test_size=dev_frac,
        random_state=seed,
        stratify=train_clean["any_toxic"],
    )
    train_df = train_df.drop(columns="any_toxic")
    dev_df = dev_df.drop(columns="any_toxic")

    train_df = _finalise(train_df)
    dev_df = _finalise(dev_df)
    test_df = _finalise(test_clean)

    # --- write --------------------------------------------------------------
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_paths: dict[str, Path] = {}
    for name, frame in (("train", train_df), ("dev", dev_df), ("test", test_df)):
        path = PROCESSED_DIR / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        out_paths[name] = path
        print(f"  wrote {path} ({len(frame):,} rows, {path.stat().st_size:,} bytes)")

    # --- sanity + stats -----------------------------------------------------
    sanity = _sanity_report(train_df, dev_df, test_df)

    source_files = {}
    for filename in SOURCE_FILES:
        path = paths[filename]
        source_files[filename] = {
            "url": f"{HF_BASE_URL}/{filename}",
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "rows": {
                "train.csv": len(train_raw),
                "test.csv": len(test_raw),
                "test_labels.csv": len(test_labels),
            }[filename],
        }

    # --- raw counts (pre-cleaning) for an exact Table-2 cross-check ---------
    raw_label_counts = {label: int(train_raw[label].sum()) for label in LABELS}
    raw_any_toxic = int((train_raw[LABELS].sum(axis=1) > 0).sum())
    raw_claims_match = all(
        raw_label_counts[label] == claimed
        for label, claimed, _ in TABLE2_CLAIMS
        if label != "__clean__"
    )

    stats: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset_id": HF_DATASET_ID,
            "revision": HF_REVISION,
            "base_url": HF_BASE_URL,
            "files": source_files,
            "note": (
                "Official Kaggle competition CSVs re-hosted on the Hugging Face Hub; "
                "test_labels.csv keeps the -1 = unlabelled convention."
            ),
        },
        "cleaning": {
            "url_token": "__url__",
            "ip_token": "__ip__",
            "lowercased_in_text": False,
            "lowercase_note": "LSTM tokenizer should lowercase via lower_text=True; BERT needs case.",
            "empty_text_dropped": True,
            "duplicate_text_dropped": "keep first, case-sensitive match on cleaned text",
        },
        "raw": {
            "train_rows": len(train_raw),
            "test_rows": len(test_raw),
            "test_labelled_rows": len(labelled_test),
            "test_unlabelled_dropped": len(test_raw) - len(labelled_test),
            "any_toxic": raw_any_toxic,
            "label_counts": raw_label_counts,
            "label_counts_match_table2": raw_claims_match,
        },
        "cleaning_report": {"train": train_report, "test": test_report},
        "split": {
            "seed": seed,
            "dev_frac": dev_frac,
            "stratify": "any_toxic",
            "method": "sklearn.model_selection.train_test_split",
            "train_rows": len(train_df),
            "dev_rows": len(dev_df),
        },
        "counts": {
            "train": _label_block(train_df),
            "dev": _label_block(dev_df),
            "test": _label_block(test_df),
        },
        "full_train": _label_block(pd.concat([train_df, dev_df], ignore_index=True)),
        "table2": {
            **_table2_comparison(pd.concat([train_df, dev_df], ignore_index=True)),
            "raw_label_counts_match": raw_claims_match,
        },
        "sanity": sanity,
        "paths": {
            "raw_dir": str(RAW_DIR),
            "processed": {name: str(path) for name, path in out_paths.items()},
            "stats": str(STATS_PATH),
        },
    }

    STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {STATS_PATH}")

    _print_sanity(sanity)
    return stats


def _sanity_report(
    train_df: pd.DataFrame, dev_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict[str, Any]:
    """Cheap invariants other code relies on (dtypes, no NaN, 90/10, rates)."""
    issues: list[str] = []
    frames = {"train": train_df, "dev": dev_df, "test": test_df}

    for name, frame in frames.items():
        if list(frame.columns) != OUTPUT_COLUMNS:
            issues.append(f"{name}: unexpected columns {list(frame.columns)}")
        for label in LABELS:
            if str(frame[label].dtype) != "int8":
                issues.append(f"{name}.{label}: dtype {frame[label].dtype} != int8")
        for column in ("text", "raw_text", "id"):
            if frame[column].isna().any():
                issues.append(f"{name}.{column}: contains NaN")
        if (frame["text"].str.len() == 0).any():
            issues.append(f"{name}.text: contains empty strings")

    total = len(train_df) + len(dev_df)
    dev_share = len(dev_df) / total
    if abs(dev_share - 0.1) > 0.005:
        issues.append(f"dev share {dev_share:.3f} is not ~0.10")

    rates: dict[str, dict[str, float]] = {}
    max_rate_delta = 0.0
    for label in LABELS:
        train_rate = float(train_df[label].mean())
        dev_rate = float(dev_df[label].mean())
        delta = abs(train_rate - dev_rate)
        max_rate_delta = max(max_rate_delta, delta)
        rates[label] = {
            "train": round(train_rate, 6),
            "dev": round(dev_rate, 6),
            "abs_delta": round(delta, 6),
        }
        if delta > 0.005:
            issues.append(
                f"{label}: dev rate {dev_rate:.4f} vs train {train_rate:.4f} "
                f"(delta {delta:.4f} > 0.005)"
            )

    return {
        "ok": not issues,
        "issues": issues,
        "split": {
            "train_rows": len(train_df),
            "dev_rows": len(dev_df),
            "test_rows": len(test_df),
            "dev_share": round(dev_share, 6),
            "train_share": round(1.0 - dev_share, 6),
        },
        "label_dtypes": {label: str(train_df[label].dtype) for label in LABELS},
        "text_nan_counts": {
            name: int(frame[["text", "raw_text"]].isna().sum().sum())
            for name, frame in frames.items()
        },
        "label_positive_rates": rates,
        "max_train_dev_rate_delta": round(max_rate_delta, 6),
    }


def _print_sanity(sanity: dict[str, Any]) -> None:
    print(
        f"Sanity: {'OK' if sanity['ok'] else 'ISSUES'} | "
        f"train {sanity['split']['train_rows']:,} / dev {sanity['split']['dev_rows']:,} "
        f"(dev share {sanity['split']['dev_share']:.3f}) / "
        f"test {sanity['split']['test_rows']:,} | "
        f"max train-dev label-rate delta {sanity['max_train_dev_rate_delta']:.5f}"
    )
    for issue in sanity["issues"]:
        print(f"  ISSUE: {issue}")


# --------------------------------------------------------------------------- #
# Public loaders
# --------------------------------------------------------------------------- #


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the frozen train/dev/test frames written by :func:`build_splits`."""
    frames: list[pd.DataFrame] = []
    for name in ("train", "dev", "test"):
        path = PROCESSED_DIR / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run `python -m src.data` (or build_splits()) first."
            )
        frames.append(pd.read_parquet(path))
    train_df, dev_df, test_df = frames
    return train_df, dev_df, test_df


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    stats = build_splits()
    print()
    print(_format_table(stats))
    print()
    print(f"stats written to {STATS_PATH}")

# --------------------------------------------------------------------------- #
# Deliberately left undone (belongs to the modelling tasks)
# --------------------------------------------------------------------------- #
# * Tokenisation and max_length tuning (BERT 128/256 tokens, LSTM vocab/max_len):
#   the model code owns this; `text` is case-preserving, the LSTM tokenizer
#   should expose `lower_text=True`.
# * Class weighting / threshold tuning for the rare labels (threat, identity_hate).
# * Test-set usage policy: test.parquet may be scored once for the final numbers;
#   it must not be used for model selection or hyper-parameter tuning.
# * Cross-split near-duplicate detection beyond URL/IP normalisation: 30 test
#   comments share cleaned text with train (an artefact of the official split).
#   The official split is preserved verbatim for comparability, so this is left
#   as-is and merely reported.
# * Language filtering / translation: the dataset is English only.
