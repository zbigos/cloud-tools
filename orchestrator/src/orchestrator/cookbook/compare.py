"""Side-by-side report of two runs: transcriptions, accuracy, and what they cost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..ml import MLJobSpec
from ..agent.run_totals import summarize
from ..store import JobStore
from . import eval_runs


def load(path: Path) -> eval_runs.Doc:
    """Read a transcription file."""
    data: eval_runs.Doc = json.loads(path.read_text(encoding="utf-8"))
    return data


def _table(rows: list[tuple[str, Any, Any]]) -> list[str]:
    cells = [(name, str(a), str(b)) for name, a, b in [("", "A", "B"), *rows]]
    wide = [max(len(row[i]) for row in cells) for i in range(3)]
    return [f"  {name:<{wide[0]}}  {a:>{wide[1]}}  {b:>{wide[2]}}" for name, a, b in cells]


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.1f}%)" if whole else "0/0"


def compare_texts(a: eval_runs.Doc, b: eval_runs.Doc) -> list[str]:
    """Where two runs of a page agree and differ. Says nothing about which one is right."""
    result = eval_runs.compare(a, b)
    rows = [(status, result.counts_a[status], result.counts_b[status])
            for status in ("certain", "uncertain", "gave_up")]
    return ["Words by status", *_table(rows), "",
            "Agreement (not accuracy: both can be wrong in the same place)",
            *eval_runs.report(result)]


def compare_with_truth(a: eval_runs.Doc, b: eval_runs.Doc, truth: eval_runs.Doc) -> list[str]:
    """How much of each run is correct, and every word it was wrongly certain about."""
    x, y = eval_runs.score(a, truth), eval_runs.score(b, truth)
    lines = ["Accuracy against the correct text", *_table([
        ("certain and correct", _share(x.certain_correct, x.certain),
         _share(y.certain_correct, y.certain)),
        ("all words correct", _share(x.correct, x.truth_words), _share(y.correct, y.truth_words)),
        ("underlines found", _share(x.underlines_found, x.underlines),
         _share(y.underlines_found, y.underlines))])]
    for name, result in (("A", x), ("B", y)):
        lines += [f"  {name} is certain but wrong at {eval_runs.place((t, w))}: "
                  f"{eval_runs.show(w)}, correct is {t.text if t else 'no word here'!r}"
                  for t, w in result.wrong_certain]
    return lines


def compare_jobs(store: JobStore, job_a: str, job_b: str) -> list[str]:
    """Turns, tokens and mishaps of two jobs, read from the database."""
    stats = []
    for job_id in (job_a, job_b):
        job = store.get_job(job_id)
        if not isinstance(job.spec, MLJobSpec):
            raise ValueError(f"{job_id} is not an ML job")
        stats.append({**summarize(job, store.get_ml_context(job_id)),
                      "name": job.name, "model": job.spec.model,
                      "prompts": job.spec.prompt_variant})
    names = ("name", "prompts", "model", "status", "turns", "prompt_tokens", "completion_tokens",
             "tool_errors", "loop_discards", "parse_failures")
    lines = ["Runs", *_table([(n.replace("_", " "), stats[0][n], stats[1][n]) for n in names])]
    if stats[0]["model"] != stats[1]["model"]:
        lines.append("  warning: the models differ, so this does not compare the prompts")
    lines += [f"  warning: {name} is an older run; its turns and tokens cover the last 50 turns only"
              for name, s in zip("AB", stats) if s["partial"]]
    return lines
