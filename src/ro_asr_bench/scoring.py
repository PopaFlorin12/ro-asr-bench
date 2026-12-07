"""Turns saved transcripts into scores. Needs no GPU and no audio."""
from __future__ import annotations

import json
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .metrics import align, bootstrap_ci, edit_distance
from .normalize import normalize, strip_diacritics


@dataclass(frozen=True)
class Run:
    model: str
    condition: str
    rows: list[dict]  # key, sentence_id, reference, text, confidence, audio_s, time_s


def load_run(path: Path) -> Run:
    model, condition = path.stem.split("__")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return Run(model, condition, sorted(rows, key=lambda r: r["key"]))


def word_errors(run: Run) -> list[int]:
    return [edit_distance(normalize(r["reference"]), normalize(r["text"])) for r in run.rows]


def score(run: Run, baseline: Run | None = None) -> dict:
    refs, hyps = [normalize(r["reference"]) for r in run.rows], [normalize(r["text"]) for r in run.rows]
    groups, lengths, errors = [r["sentence_id"] for r in run.rows], [len(r) for r in refs], word_errors(run)
    total = sum(lengths)
    chars = [(" ".join(r), " ".join(h)) for r, h in zip(refs, hyps)]
    plain = sum(edit_distance(strip_diacritics(r), strip_diacritics(h)) for r, h in zip(refs, hyps))
    result = {
        "model": run.model,
        "condition": run.condition,
        "utterances": len(run.rows),
        "wer": sum(errors) / total,
        "wer_ci": bootstrap_ci(errors, lengths, groups),
        "wer_no_diacritics": plain / total,
        "cer": sum(edit_distance(r, h) for r, h in chars) / sum(len(r) for r, _ in chars),
        "speed": sum(r["audio_s"] for r in run.rows) / max(sum(r["time_s"] for r in run.rows), 1e-9),
    }
    if baseline is not None:
        if [r["key"] for r in baseline.rows] != [r["key"] for r in run.rows]:
            raise ValueError(f"{run.model} and {baseline.model} were not run on the same recordings")
        result["delta_ci"] = bootstrap_ci(errors, lengths, groups, word_errors(baseline))
    return result


def top_errors(run: Run, count: int = 15) -> list[tuple[tuple[str, str], int]]:
    edits = Counter(e for r in run.rows for e in align(normalize(r["reference"]), normalize(r["text"])))
    return edits.most_common(count)


def cascade(first: Run, second: Run, folds: int = 2) -> tuple[Run, float]:
    """Keep `first` unless its confidence is below a threshold, then use `second`.

    The threshold for each fold is chosen on the other folds, and folds are split by sentence, so
    no utterance is scored with a threshold that was tuned on it. Also returns the share of
    utterances that needed the second model.
    """
    if [r["key"] for r in first.rows] != [r["key"] for r in second.rows]:
        raise ValueError("cascade needs two runs on the same recordings")
    errors_a, errors_b = np.array(word_errors(first)), np.array(word_errors(second))
    confidence = np.array([r["confidence"] for r in first.rows])
    fold = np.array([zlib.crc32(r["sentence_id"].encode()) % folds for r in first.rows])
    use_second = np.zeros(len(fold), dtype=bool)
    for k in range(folds):
        train = fold != k
        candidates = np.concatenate([[-np.inf], np.quantile(confidence[train], np.linspace(0, 1, 41)), [np.inf]])
        totals = [np.where(confidence[train] < t, errors_b[train], errors_a[train]).sum() for t in candidates]
        use_second[fold == k] = confidence[fold == k] < candidates[int(np.argmin(totals))]
    rows = [
        {**b, "time_s": a["time_s"] + b["time_s"]} if swap else a
        for a, b, swap in zip(first.rows, second.rows, use_second)
    ]
    return Run(f"{first.model} → {second.model}", first.condition, rows), float(use_second.mean())
