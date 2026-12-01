"""`scores`: judge progress per feedback key from feedback stats (synthetic, no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from self_improve_cli.cli.main import main
from self_improve_cli.domain import (
    ExperimentListing,
    ExperimentRunRef,
    FeedbackScore,
    summarize_scores,
)
from self_improve_cli.sources import langsmith as ls_module


def _listing(runs: list[ExperimentRunRef], complete: bool = True) -> ExperimentListing:
    return ExperimentListing(
        name="exp", session_id="s-1", dataset_id="d-1", conditions={}, runs=runs, complete=complete
    )


def _ref(rid: str, status: str | None, *feedback: FeedbackScore) -> ExperimentRunRef:
    return ExperimentRunRef(
        run_id=rid, trace_id=rid, example_id="ex", status=status, feedback=list(feedback)
    )


def test_summarize_counts_partial_keys_and_means():
    runs = [
        _ref("r1", "success", FeedbackScore("a", 1.0, 1), FeedbackScore("voice", 0.5, 1)),
        _ref("r2", "success", FeedbackScore("a", 0.0, 1)),
        _ref("r3", "pending"),
    ]
    out = summarize_scores(_listing(runs))
    assert out["runs"] == 3
    assert out["status_counts"] == {"pending": 1, "success": 2}
    assert out["keys"] == [
        {"key": "a", "scored": 2, "total": 3, "numeric_points": 2, "mean": 0.5},
        {"key": "voice", "scored": 1, "total": 3, "numeric_points": 1, "mean": 0.5},
    ]


def test_summarize_note_without_numeric_score_counts_as_scored():
    # Observed live: a note with no numeric score has avg None and n 0 in feedback_stats.
    runs = [
        _ref("r1", "success", FeedbackScore("label", None, 0)),
        _ref("r2", "success", FeedbackScore("label", 0.4, 2)),
    ]
    (key,) = summarize_scores(_listing(runs))["keys"]
    assert key == {"key": "label", "scored": 2, "total": 2, "numeric_points": 2, "mean": 0.4}


def test_summarize_no_numeric_score_has_no_mean():
    runs = [_ref("r1", "success", FeedbackScore("label", None, None))]
    (key,) = summarize_scores(_listing(runs))["keys"]
    assert key == {"key": "label", "scored": 1, "total": 1, "numeric_points": 0, "mean": None}


class _Pages:
    def __init__(self, items):
        self._items = items

    def __aiter__(self):
        async def gen():
            for item in self._items:
                yield item

        return gen()


@pytest.fixture
def fake_client(monkeypatch):
    monkeypatch.delenv("LANGSMITH_ALLOWED_PROJECTS", raising=False)
    stats = {
        "correctness": NS(avg=1.0, n=1, comments=["the user jane.doe@example.com said"]),
        "voice": {"avg": 0.0, "n": 1, "comments": ["secret judge comment"]},
    }
    items = [
        NS(
            id="ex-1",
            inputs={"q": "private input"},
            runs=[NS(id="r1", trace_id="r1", status="success", feedback_stats=stats)],
        ),
        NS(
            id="ex-2",
            runs=[NS(id="r2", trace_id="r2", status="success", feedback_stats={})],
        ),
    ]
    session = NS(id="s-1", reference_dataset_id="d-1", start_time=None, end_time=None, extra={})

    async def aread_project(project_name):
        return session

    client = NS(
        aread_project=aread_project,
        datasets=NS(experiment_runs=NS(query=lambda *a, **kw: _Pages(items))),
    )
    monkeypatch.setattr(ls_module, "_get_client", lambda *a, **kw: client)


def test_scores_cli_json_has_keys_and_numbers_only(fake_client, capsys):
    assert main(["scores", "exp", "--format", "json"]) == 0
    raw = capsys.readouterr().out
    out = json.loads(raw)
    assert out["runs"] == 2
    assert [(k["key"], k["scored"], k["total"], k["mean"]) for k in out["keys"]] == [
        ("correctness", 1, 2, 1.0),
        ("voice", 1, 2, 0.0),
    ]
    for secret in ("jane.doe", "secret judge comment", "private input"):
        assert secret not in raw


def test_scores_cli_markdown(fake_client, capsys):
    assert main(["scores", "exp"]) == 0
    raw = capsys.readouterr().out
    assert "Runs listed: 2 (2 success)" in raw
    assert "| correctness | 1/2 | 1.000 |" in raw
    assert "secret judge comment" not in raw and "jane.doe" not in raw


def test_scores_cli_rejects_non_experiment(monkeypatch, capsys):
    monkeypatch.delenv("LANGSMITH_ALLOWED_PROJECTS", raising=False)

    async def aread_project(project_name):
        return NS(id="s-1", reference_dataset_id=None)

    monkeypatch.setattr(ls_module, "_get_client", lambda *a, **kw: NS(aread_project=aread_project))
    assert main(["scores", "not-an-exp"]) != 0
    assert "not an experiment" in capsys.readouterr().err
