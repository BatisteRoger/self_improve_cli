"""LangSmith trace source adapter.

Normalizes LangSmith SDK Run objects into the canonical domain model.
SDK-specific objects stop here — nothing downstream imports langsmith.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from self_improve_cli.domain import (
    ExperimentListing,
    ExperimentRunRef,
    FeedbackScore,
    Message,
    ProjectSummary,
    Run,
    RunResolution,
    RunSummary,
    RunType,
    ToolCall,
    Trace,
)
from self_improve_cli.sources import (
    TraceSource,
    _input_messages,
    _output_message,
)
from self_improve_cli.sources.langsmith_url import (
    LangSmithRunRef,
    is_url,
    parse_langsmith_run_url,
    uuid7_timestamp,
)

logger = logging.getLogger(__name__)

# SmithDB-backed API uses uppercase SCREAMING_SNAKE_CASE selects.
# Default selects is ["ID"] only — we must explicitly request every field.
_LIST_SELECTS = [
    "ID",
    "TRACE_ID",
    "NAME",
    "RUN_TYPE",
    "STATUS",
    "START_TIME",
    "END_TIME",
    "ERROR",
    "TOTAL_TOKENS",
    "PROMPT_TOKENS",
    "COMPLETION_TOKENS",
]

# Full field set for fetch_trace. _sdk_run_to_canonical maps the modeled
# fields and keeps every other returned field in Run.extra, so a field missing
# here is silently absent downstream. EXTRA carries invocation_params (bound
# tools, model settings), read by the `tools` view.
_FULL_SELECTS = [
    "ID",
    "TRACE_ID",
    "RUN_TYPE",
    "NAME",
    "PARENT_RUN_IDS",
    "DOTTED_ORDER",
    "STATUS",
    "START_TIME",
    "END_TIME",
    "TOTAL_TOKENS",
    "PROMPT_TOKENS",
    "COMPLETION_TOKENS",
    "ERROR",
    "INPUTS",
    "OUTPUTS",
    "METADATA",
    "TAGS",
    "EXTRA",
]

# `search` (SLN-69): what matching and the result line need, nothing more.
# METADATA carries the model name (`ls_model_name`) and the metadata filter keys.
_SEARCH_SELECTS = ["ID", "TRACE_ID", "NAME", "RUN_TYPE", "START_TIME", "OUTPUTS", "METADATA"]
_SEARCH_PAGE_SIZE = 500


def _filter_literal(value: str) -> str:
    """Quote a value for the LangSmith filter query language."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_search_filter(text: str | None, metadata: list[tuple[str, str]]) -> str | None:
    """Server-side filter for `search`: full-text `search(...)` AND metadata equalities.

    The full-text search covers the whole run (inputs too), so it only narrows
    the scan; the caller confirms the match in the output text.
    """
    clauses = [f"search({_filter_literal(text)})"] if text else []
    clauses += [
        f"and(eq(metadata_key, {_filter_literal(k)}), eq(metadata_value, {_filter_literal(v)}))"
        for k, v in metadata
    ]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else f"and({', '.join(clauses)})"


# traces.query defaults min_start_time to 24h ago, which would silently
# hide older traces. Use a wide window to preserve the legacy "most recent
# N regardless of age" behaviour.
_LIST_MIN_START_DAYS = 90

# The v2 traces API rejects page_size > 100 with a 400 ("page_size must not
# exceed 100"). The paginator fetches further pages, so `limit` can exceed it.
_TRACES_MAX_PAGE_SIZE = 100


def _get_client(workspace_id: str | None = None) -> Any:
    """Build a LangSmith client from environment variables.

    Requires LANGSMITH_API_KEY in the environment. Raises RuntimeError if
    missing.

    Args:
        workspace_id: Optional LangSmith workspace UUID for non-default
            workspaces (e.g. Flows). If None, uses the default workspace.
    """
    try:
        from langsmith import Client  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "langsmith is not installed. Install with: pip install 'self-improve-cli[langsmith]'"
        ) from exc

    api_key = os.environ.get("LANGSMITH_API_KEY")
    if not api_key:
        raise RuntimeError(
            "LANGSMITH_API_KEY is not set. Run `self-improve init` to create a .env file."
        )
    endpoint = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    logger.debug(
        "Creating LangSmith client (endpoint=%s, workspace=%s)", endpoint, workspace_id or "default"
    )
    kwargs: dict[str, Any] = {"api_url": endpoint, "api_key": api_key}
    if workspace_id:
        kwargs["workspace_id"] = workspace_id
    return Client(**kwargs)


def _get_project_name() -> str:
    """Return the LangSmith project name from the environment."""
    return os.environ.get("LANGSMITH_PROJECT") or os.environ.get("LANGCHAIN_PROJECT") or ""


def _get_allowed_projects() -> list[str]:
    """Return the list of allowed project patterns from the environment.

    Empty/unset means all projects are allowed (gated by API key permissions).
    """
    raw = os.environ.get("LANGSMITH_ALLOWED_PROJECTS", "").strip()
    if not raw:
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


def _check_project_allowed(project: str) -> None:
    """Raise PermissionError if the project is not in the allowlist.

    If no allowlist is configured, all projects are allowed.
    Patterns use fnmatch syntax (*, ?, [seq]).
    """
    allowed = _get_allowed_projects()
    if not allowed:
        return
    if not any(fnmatch.fnmatch(project, pattern) for pattern in allowed):
        raise PermissionError(
            f"Project '{project}' is not in the allowed list. "
            f"Allowed patterns: {', '.join(allowed)}. "
            "Set LANGSMITH_ALLOWED_PROJECTS in .env to adjust, or leave it empty "
            "to allow all projects."
        )


def _parse_run_type(raw: str | None) -> RunType:
    if raw is None:
        return RunType.OTHER
    try:
        # SmithDB API returns uppercase ("LLM", "TOOL", ...); legacy API
        # returned lowercase. Our enum values are lowercase, so normalise.
        return RunType(raw.lower() if isinstance(raw, str) else raw)
    except ValueError:
        return RunType.OTHER


def _sdk_run_to_summary(sdk_run: Any) -> RunSummary:
    """Convert a LangSmith SDK Run (lightweight) to a RunSummary."""
    return RunSummary(
        id=str(sdk_run.id),
        trace_id=str(sdk_run.trace_id),
        name=sdk_run.name,
        run_type=_parse_run_type(getattr(sdk_run, "run_type", None)),
        status=sdk_run.status,
        start_time=str(sdk_run.start_time) if sdk_run.start_time else None,
        total_tokens=sdk_run.total_tokens,
        error=sdk_run.error,
    )


def _trace_to_summary(trace: Any) -> RunSummary:
    """Convert a SmithDB Trace (from traces.query) to a RunSummary.

    traces.query returns Trace objects with root_run + trace_aggregates.
    total_tokens lives on trace_aggregates, not on root_run.
    """
    root = trace.root_run
    if root is None:
        raise ValueError("Trace has no root_run")
    agg = getattr(trace, "trace_aggregates", None)
    total_tokens = getattr(agg, "total_tokens", None) if agg else None
    return RunSummary(
        id=str(root.id),
        trace_id=str(root.trace_id),
        name=root.name,
        run_type=_parse_run_type(getattr(root, "run_type", None)),
        status=root.status,
        start_time=str(root.start_time) if root.start_time else None,
        total_tokens=total_tokens,
        error=root.error,
    )


def _run_async(coro: Any) -> Any:
    """Run a coroutine from synchronous context.

    The CLI is fully synchronous. The SmithDB-backed SDK methods are async,
    so we wrap each call in asyncio.run(). This is safe because the CLI
    never runs inside an existing event loop.
    """
    return asyncio.run(coro)


def _sdk_run_to_canonical(sdk_run: Any) -> Run:
    """Convert a full LangSmith SDK Run to a canonical Run."""
    run_dict = sdk_run.dict() if hasattr(sdk_run, "dict") else dict(sdk_run)

    input_msgs_raw = _input_messages(run_dict)
    output_msg_raw = _output_message(run_dict)

    input_messages = [
        Message(
            role=m["role"],
            text=m["text"],
            tool_calls=[
                ToolCall(
                    name=tc.get("name", "?"),
                    args=tc.get("args", {}) if isinstance(tc.get("args"), dict) else {},
                    id=tc.get("id"),
                )
                for tc in m["tool_calls"]
                if isinstance(tc, dict)
            ],
            tool_call_id=m["tool_call_id"],
        )
        for m in input_msgs_raw
    ]

    output_message = None
    if output_msg_raw:
        output_message = Message(
            role=output_msg_raw["role"],
            text=output_msg_raw["text"],
            tool_calls=[
                ToolCall(
                    name=tc.get("name", "?"),
                    args=tc.get("args", {}) if isinstance(tc.get("args"), dict) else {},
                    id=tc.get("id"),
                )
                for tc in output_msg_raw["tool_calls"]
                if isinstance(tc, dict)
            ],
            tool_call_id=output_msg_raw["tool_call_id"],
        )

    # SmithDB API replaces parent_run_id (single) with parent_run_ids
    # (list of all ancestors, root first). The direct parent is the last
    # element. Fall back to parent_run_id for legacy API compatibility.
    _parent_ids = run_dict.get("parent_run_ids") or []
    _pid = _parent_ids[-1] if _parent_ids else run_dict.get("parent_run_id")
    _dotted = run_dict.get("dotted_order")
    return Run(
        id=str(run_dict.get("id", "")),
        trace_id=str(run_dict.get("trace_id", "")),
        run_type=_parse_run_type(run_dict.get("run_type")),
        name=run_dict.get("name", ""),
        parent_run_id=str(_pid) if _pid is not None else None,
        dotted_order=str(_dotted) if _dotted is not None else None,
        status=run_dict.get("status"),
        start_time=str(run_dict.get("start_time")) if run_dict.get("start_time") else None,
        end_time=str(run_dict.get("end_time")) if run_dict.get("end_time") else None,
        total_tokens=run_dict.get("total_tokens"),
        prompt_tokens=run_dict.get("prompt_tokens"),
        completion_tokens=run_dict.get("completion_tokens"),
        error=run_dict.get("error"),
        inputs=run_dict.get("inputs") or {},
        outputs=run_dict.get("outputs") or {},
        input_messages=input_messages,
        output_message=output_message,
        extra={
            k: v
            for k, v in run_dict.items()
            if k
            not in {
                "id",
                "trace_id",
                "run_type",
                "name",
                "parent_run_id",
                "parent_run_ids",
                "dotted_order",
                "status",
                "start_time",
                "end_time",
                "total_tokens",
                "prompt_tokens",
                "completion_tokens",
                "error",
                "inputs",
                "outputs",
            }
        },
    )


_FEEDBACK_LIMIT = 100

# datasets.experiment_runs.query selects (strict allowlist; unknown -> 422).
# No INPUTS/OUTPUTS/EXTRA/METADATA: only what the listing uses crosses the wire;
# trace content and token usage come from fetch_trace, then anonymization.
_EXPERIMENT_SELECTS = [
    "ID",
    "NAME",
    "STATUS",
    "TRACE_ID",
    "PROJECT_ID",
    "REFERENCE_EXAMPLE_ID",
    "FEEDBACK_STATS",
]
_EXPERIMENT_MAX_RUNS = 5000


def _iso(v: Any) -> str | None:
    return v.isoformat() if hasattr(v, "isoformat") else (str(v) if v else None)


def _experiment_conditions(session: Any) -> dict[str, Any]:
    """Run conditions from the session metadata recorded by SDK `evaluate()`.

    Only these fields cross the boundary (git remote/branch are dropped).
    Absent keys stay None: unavailable, never guessed.
    """
    meta = (getattr(session, "extra", None) or {}).get("metadata") or {}
    git_raw = meta.get("git")
    git: dict[str, Any] = git_raw if isinstance(git_raw, dict) else {}
    return {
        "start_time": _iso(getattr(session, "start_time", None)),
        "end_time": _iso(getattr(session, "end_time", None)),
        "revision_id": meta.get("revision_id"),
        "git_commit": git.get("commit"),
        "git_dirty": git.get("dirty"),
        "dataset_version": meta.get("dataset_version"),
        "dataset_splits": meta.get("dataset_splits"),
    }


def _feedback_stats_to_scores(stats: Any) -> list[FeedbackScore]:
    """Key + mean numeric score + point count per key; comments are dropped here."""
    out: list[FeedbackScore] = []
    for key, st in (stats or {}).items():
        avg = st.get("avg") if isinstance(st, dict) else getattr(st, "avg", None)
        n = st.get("n") if isinstance(st, dict) else getattr(st, "n", None)
        num = float(avg) if isinstance(avg, (int, float)) else None
        count = n if isinstance(n, int) and not isinstance(n, bool) else None
        out.append(FeedbackScore(key=str(key), score=num, n=count))
    return out


def _sdk_feedback_to_score(fb: Any) -> FeedbackScore:
    """Keep key + numeric score only (bool counts as 0/1)."""
    score = getattr(fb, "score", None)
    numeric = float(score) if isinstance(score, (bool, int, float)) else None
    return FeedbackScore(key=str(getattr(fb, "key", "")), score=numeric)


# threads.list_traces selects: previews only (bounded, server-side), never the
# full INPUTS/OUTPUTS, which can weigh hundreds of KB per turn.
_THREAD_SELECTS = [
    "TRACE_ID",
    "NAME",
    "START_TIME",
    "END_TIME",
    "TOTAL_TOKENS",
    "ERROR",
    "INPUTS_PREVIEW",
    "OUTPUTS_PREVIEW",
]
_THREAD_MAX_TURNS = 200


@dataclass
class ThreadTurns:
    """Root runs of one thread, oldest first. Content is NOT anonymized yet."""

    project_id: str
    project_name: str
    runs: list[Run]
    truncated: bool = False


def _thread_trace_to_run(item: Any) -> Run:
    """Map a ``threads.list_traces`` item to a canonical root Run.

    The list does not return a status: it is derived from the error and the
    end time (``error``, ``pending`` when not ended, else ``success``).
    """
    error = getattr(item, "error", None)
    end = getattr(item, "end_time", None)
    start = getattr(item, "start_time", None)
    status = "error" if error else ("pending" if end is None else "success")
    trace_id = str(item.trace_id)
    return Run(
        id=trace_id,
        trace_id=trace_id,
        run_type=RunType.CHAIN,
        name=getattr(item, "name", None) or "",
        status=status,
        start_time=_iso(start),
        end_time=_iso(end),
        total_tokens=getattr(item, "total_tokens", None),
        error=error,
        inputs={"preview": getattr(item, "inputs_preview", None) or ""},
        outputs={"preview": getattr(item, "outputs_preview", None) or ""},
    )


class LangSmithSource(TraceSource):
    """LangSmith trace source. Requires LANGSMITH_API_KEY in the environment."""

    def __init__(self, project_name: str | None = None, client: Any | None = None) -> None:
        self._project_name = project_name or _get_project_name()
        self._client = client
        self._project_id_cache: str | None = None

    @property
    def project_name(self) -> str:
        """The effective LangSmith project name (may be empty if unconfigured)."""
        return self._project_name

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = _get_client()
        return self._client

    def _resolve_project(self) -> str:
        if not self._project_name:
            raise RuntimeError(
                "No LangSmith project name configured. Set LANGSMITH_PROJECT in .env "
                "or pass --project."
            )
        _check_project_allowed(self._project_name)
        return self._project_name

    async def _resolve_project_id_async(self) -> str:
        """Resolve the configured project name to a SmithDB project UUID.

        SmithDB-backed methods require project_ids (UUIDs), not project
        names. Caches the result on the instance to avoid repeated lookups.
        """
        if self._project_id_cache is not None:
            return self._project_id_cache
        project_name = self._resolve_project()
        client = self._get_client()
        logger.info("Resolving project UUID for %s", project_name)
        project = await client.aread_project(project_name=project_name)
        self._project_id_cache = str(project.id)
        logger.info("Project %s -> UUID %s", project_name, self._project_id_cache)
        return self._project_id_cache

    def _resolve_project_id(self) -> str:
        return _run_async(self._resolve_project_id_async())

    def list_root_runs(self, limit: int = 20) -> list[RunSummary]:
        client = self._get_client()
        project = self._resolve_project()
        logger.info("Listing root runs (project=%s, limit=%s)", project, limit)
        start = time.monotonic()

        async def _fetch() -> list[Any]:
            project_id = await self._resolve_project_id_async()
            min_start = datetime.now(UTC) - timedelta(days=_LIST_MIN_START_DAYS)
            results: list[Any] = []
            async for trace in client.traces.query(
                project_id=project_id,
                selects=_LIST_SELECTS,
                min_start_time=min_start,
                page_size=min(limit, _TRACES_MAX_PAGE_SIZE),
            ):
                results.append(trace)
                if len(results) >= limit:
                    break
            return results

        traces = _run_async(_fetch())
        logger.info("Found %d root runs in %.2fs", len(traces), time.monotonic() - start)
        return [_trace_to_summary(t) for t in traces]

    def list_runs_by_type(self, run_type: str, limit: int = 20) -> list[RunSummary]:
        client = self._get_client()
        project = self._resolve_project()
        logger.info(
            "Listing runs by type (project=%s, run_type=%s, limit=%s)", project, run_type, limit
        )
        start = time.monotonic()

        async def _fetch() -> list[Any]:
            project_id = await self._resolve_project_id_async()
            min_start = datetime.now(UTC) - timedelta(days=_LIST_MIN_START_DAYS)
            results: list[Any] = []
            async for run in client.runs.query(
                project_ids=[project_id],
                run_type=run_type.upper(),
                selects=_LIST_SELECTS,
                min_start_time=min_start,
                page_size=min(limit, 1000),
            ):
                results.append(run)
                if len(results) >= limit:
                    break
            return results

        runs = _run_async(_fetch())
        logger.info("Found %d %s runs in %.2fs", len(runs), run_type, time.monotonic() - start)
        return [_sdk_run_to_summary(r) for r in runs]

    def scan_runs(
        self,
        *,
        run_type: str,
        since_days: int,
        filter_expr: str | None,
        on_run: Callable[[Run], bool],
    ) -> bool:
        """Stream runs of a type started in the last `since_days` days to `on_run`.

        Only the fields `search` reads cross the wire (`_SEARCH_SELECTS`). The
        runs are raw (not anonymized): `on_run` must not persist or print them.
        `on_run` returns False to stop. Returns True when the window was
        exhausted, False when `on_run` stopped the scan.
        """
        client = self._get_client()
        project = self._resolve_project()
        logger.info(
            "Scanning runs (project=%s, run_type=%s, since_days=%s, filter=%s)",
            project,
            run_type,
            since_days,
            filter_expr,
        )

        async def _scan() -> bool:
            project_id = await self._resolve_project_id_async()
            kwargs: dict[str, Any] = {
                "project_ids": [project_id],
                "run_type": run_type.upper(),
                "selects": _SEARCH_SELECTS,
                "min_start_time": datetime.now(UTC) - timedelta(days=since_days),
                "page_size": _SEARCH_PAGE_SIZE,
            }
            if filter_expr:
                kwargs["filter"] = filter_expr
            async for sdk_run in client.runs.query(**kwargs):
                if not on_run(_sdk_run_to_canonical(sdk_run)):
                    return False
            return True

        return _run_async(_scan())

    def fetch_trace(self, trace_id: str, project_id: str | None = None) -> Trace:
        """Download all runs of a trace and return a canonical Trace.

        Returns a Trace with sanitized=False. The caller is responsible for
        anonymizing before persistence.

        When ``project_id`` is provided, it is used to scope the query instead
        of the configured project name. This matters when the trace lives in a
        different project than the default one (e.g. when resolving from a run
        ID that belongs to another project).
        """
        client = self._get_client()
        if project_id:
            logger.info("Fetching trace %s (project_id=%s)", trace_id, project_id)
        else:
            project = self._resolve_project()
            logger.info("Fetching trace %s (project=%s)", trace_id, project)

        async def _fetch() -> list[Any]:
            pid = project_id or await self._resolve_project_id_async()
            response = await client.traces.list_runs(
                trace_id=trace_id,
                project_id=pid,
                selects=_FULL_SELECTS,
            )
            return response.items or []

        start = time.monotonic()
        sdk_runs = _run_async(_fetch())
        sdk_runs.sort(key=lambda r: r.dotted_order or "")
        logger.info(
            "Fetched %d runs for trace %s in %.2fs",
            len(sdk_runs),
            trace_id,
            time.monotonic() - start,
        )

        canonical_runs = [_sdk_run_to_canonical(r) for r in sdk_runs]
        return Trace(
            trace_id=trace_id,
            runs=canonical_runs,
            sanitized=False,
            source="langsmith",
        )

    def resolve_trace_id(self, run_id: str) -> RunResolution:
        """Resolve a run ID or a LangSmith UI run URL to its trace ID and project.

        A run URL carries the project ID (and usually the trace ID): a URL
        with both resolves with no API call; otherwise runs.retrieve is called
        in the URL's project. Only IDs are read from the URL; API calls go to
        the configured endpoint, never to the URL host.

        A bare run ID uses runs.retrieve, which requires a project: the
        LangSmith API has no global lookup by run ID. The run must live in
        the configured project (LANGSMITH_PROJECT or --project).

        The allowlist (LANGSMITH_ALLOWED_PROJECTS) applies in both cases.
        For a UUIDv7 run ID, its embedded timestamp is passed as start_time
        to speed up retrieval.

        Raises RuntimeError (surfaced by the CLI as a clean error) when no
        project is known, the URL is malformed, or the run is not found.
        """
        from langsmith import NotFoundError  # type: ignore[import-not-found]

        url_ref: LangSmithRunRef | None = None
        if is_url(run_id):
            try:
                url_ref = parse_langsmith_run_url(run_id)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
            run_id = url_ref.run_id

        if url_ref is not None and url_ref.project_id:
            self._check_project_id_allowed(url_ref.project_id)
            if url_ref.trace_id:
                logger.info("Resolved run %s from URL without an API call", run_id)
                return RunResolution(trace_id=url_ref.trace_id, project_id=url_ref.project_id)
            project_id = url_ref.project_id
            where = f"project_id={project_id} (from the URL)"
        else:
            project_name = self._project_name
            if not project_name:
                raise RuntimeError(
                    f"Cannot resolve run {run_id}: no LangSmith project configured. "
                    "Paste the LangSmith run URL instead of the run ID, or set "
                    "LANGSMITH_PROJECT in .env or pass --project <name> (the project "
                    "the run belongs to)."
                )
            _check_project_allowed(project_name)
            project_id = self._resolve_project_id()
            where = f"project '{project_name}'"

        start_time = (url_ref.start_time if url_ref else None) or uuid7_timestamp(run_id)
        client = self._get_client()
        try:
            return self._resolve_trace_id_via_runs_retrieve(client, run_id, project_id, start_time)
        except NotFoundError as exc:
            raise RuntimeError(
                f"Run {run_id} not found in {where}. If the run lives in another "
                "project, paste its LangSmith run URL (it carries the project) "
                "or rerun with --project <name>."
            ) from exc

    def _check_project_id_allowed(self, project_id: str) -> None:
        """Apply the name allowlist to a project known only by its UUID.

        No allowlist: no API call. Otherwise the project name is read
        (read-only) and checked like any --project name.
        """
        if not _get_allowed_projects():
            return
        client = self._get_client()
        project = _run_async(client.aread_project(project_id=project_id))
        _check_project_allowed(str(project.name))

    def _resolve_trace_id_via_runs_retrieve(
        self,
        client: Any,
        run_id: str,
        project_id: str,
        start_time: datetime | None = None,
    ) -> RunResolution:
        """SmithDB-native: resolve via runs.retrieve (requires project_id).

        start_time speeds up retrieval. No retry without it on 404: observed
        2026-11-09, a run looked up in the wrong project returns 404 with
        start_time but HTTP 500 without it.
        """

        async def _do() -> RunResolution:
            kwargs: dict[str, Any] = {"start_time": start_time} if start_time else {}
            sdk_run = await client.runs.retrieve(
                run_id=run_id,
                project_id=project_id,
                selects=["ID", "TRACE_ID", "PROJECT_ID"],
                **kwargs,
            )
            trace_id = str(sdk_run.trace_id)
            pid = getattr(sdk_run, "project_id", None) or project_id
            return RunResolution(trace_id=trace_id, project_id=str(pid))

        logger.info(
            "Resolving run %s via runs.retrieve (project_id=%s, start_time=%s)",
            run_id,
            project_id,
            start_time.isoformat() if start_time else None,
        )
        start = time.monotonic()
        result = _run_async(_do())
        logger.info(
            "Resolved run %s -> trace_id %s (project_id=%s) in %.2fs",
            run_id,
            result.trace_id,
            result.project_id,
            time.monotonic() - start,
        )
        return result

    def fetch_feedback(self, trace_id: str) -> list[FeedbackScore]:
        """Return feedback scores on the trace's root run (root run ID == trace ID).

        Only key and numeric score cross the boundary: comments and free-text
        values are not anonymized and are dropped here.
        """
        client = self._get_client()
        logger.info("Listing feedback for trace %s", trace_id)
        return [
            _sdk_feedback_to_score(fb)
            for fb in client.list_feedback(run_ids=[trace_id], limit=_FEEDBACK_LIMIT)
        ]

    def list_thread_turns(
        self, thread_id: str, project_id: str | None = None, limit: int = _THREAD_MAX_TURNS
    ) -> ThreadTurns:
        """List a thread's root runs (one per turn), oldest first.

        Uses LangSmith's thread grouping (``threads.list_traces``), which keys
        traces on the standard thread metadata (``session_id``, ``thread_id``
        or ``conversation_id``). Only server-side previews of the root input
        and output cross this boundary, never full inputs/outputs; the caller
        anonymizes them before display.

        ``project_id`` (e.g. from a thread URL) takes precedence over the
        configured project name. The allowlist applies in both cases.
        """
        client = self._get_client()
        if project_id:
            # Read the name once: for the allowlist and for next-step commands.
            pid = project_id
            project_name = str(_run_async(client.aread_project(project_id=pid)).name)
            _check_project_allowed(project_name)
        else:
            pid = self._resolve_project_id()
            project_name = self._project_name
        logger.info("Listing traces of thread %s (project_id=%s)", thread_id, pid)

        async def _fetch() -> tuple[list[Any], bool]:
            items: list[Any] = []
            async for item in client.threads.list_traces(
                thread_id, project_id=pid, page_size=100, selects=_THREAD_SELECTS
            ):
                if len(items) >= limit:
                    return items, True
                items.append(item)
            return items, False

        start = time.monotonic()
        items, truncated = _run_async(_fetch())
        logger.info(
            "Found %d traces for thread %s in %.2fs",
            len(items),
            thread_id,
            time.monotonic() - start,
        )
        runs = [_thread_trace_to_run(t) for t in items]
        runs.sort(key=lambda r: r.start_time or "")
        return ThreadTurns(
            project_id=pid, project_name=project_name, runs=runs, truncated=truncated
        )

    def fetch_experiment(self, name: str) -> ExperimentListing:
        """List an experiment session's root runs grouped by dataset example.

        The allowlist applies to the experiment name (sessions are tracing
        projects). Example inputs/outputs and feedback comments never cross
        this boundary. Runs are deduplicated by run ID.
        """
        _check_project_allowed(name)
        client = self._get_client()
        logger.info("Listing experiment %s", name)

        async def _fetch() -> tuple[Any, list[ExperimentRunRef], bool]:
            session = await client.aread_project(project_name=name)
            if getattr(session, "reference_dataset_id", None) is None:
                raise ValueError(f"Project '{name}' is not an experiment (no reference dataset).")
            seen: set[str] = set()
            refs: list[ExperimentRunRef] = []
            async for item in client.datasets.experiment_runs.query(
                str(session.reference_dataset_id),
                experiment_ids=[str(session.id)],
                page_size=20,
                selects=_EXPERIMENT_SELECTS,
            ):
                for run in item.runs or []:
                    if run.id is None or str(run.id) in seen:
                        continue
                    seen.add(str(run.id))
                    refs.append(
                        ExperimentRunRef(
                            run_id=str(run.id),
                            trace_id=str(run.trace_id or run.id),
                            example_id=str(item.id),
                            status=run.status,
                            feedback=_feedback_stats_to_scores(run.feedback_stats),
                        )
                    )
                if len(refs) >= _EXPERIMENT_MAX_RUNS:
                    logger.warning("Experiment run cap (%d) reached", _EXPERIMENT_MAX_RUNS)
                    return session, refs, False
            return session, refs, True

        session, refs, complete = _run_async(_fetch())
        return ExperimentListing(
            name=name,
            session_id=str(session.id),
            dataset_id=str(session.reference_dataset_id),
            conditions=_experiment_conditions(session),
            runs=sorted(refs, key=lambda r: (r.example_id, r.run_id)),
            complete=complete,
        )

    def list_projects(self, limit: int = 50) -> list[ProjectSummary]:
        """List accessible LangSmith projects, most recent first."""
        client = self._get_client()
        logger.info("Listing projects (limit=%s)", limit)
        start = time.monotonic()
        projects = list(client.list_projects(limit=limit))
        logger.info("Found %d projects in %.2fs", len(projects), time.monotonic() - start)
        return [
            ProjectSummary(
                id=str(p.id),
                name=p.name,
                run_count=getattr(p, "run_count", None),
            )
            for p in projects
        ]

    def pull_prompt(
        self, name: str, tag: str | None = None, workspace_id: str | None = None
    ) -> str:
        """Pull a prompt from LangSmith Prompt Hub and return its template text.

        Args:
            name: The prompt name without tag (e.g. "react_agent").
            tag: The environment tag (e.g. "prod", "staging", "test").
                 If None, pulls the latest.
            workspace_id: Optional LangSmith workspace UUID for non-default
                 workspaces (e.g. Workspace 2). If None, uses the default workspace.

        Returns:
            The prompt template string. For ChatPromptTemplate prompts (the
            common case), all message templates are joined with newlines.

        Raises:
            ImportError: If langsmith is not installed.
            RuntimeError: If the prompt is not found or the manifest cannot
                be parsed.
        """
        # Use a workspace-specific client when workspace_id is provided,
        # since workspace_id is a Client constructor parameter, not a
        # per-call parameter in the LangSmith Python SDK.
        if workspace_id:
            client = _get_client(workspace_id=workspace_id)
        else:
            client = self._get_client()
        full_name = f"{name}:{tag}" if tag else name
        logger.info("Pulling prompt %s (workspace=%s)", full_name, workspace_id or "default")
        commit = client.pull_prompt_commit(full_name, include_model=False)
        return _extract_template_from_manifest(commit.manifest)


def _extract_template_from_manifest(manifest: Any) -> str:
    """Extract the template text from a LangSmith prompt manifest dict.

    LangSmith stores prompts as serialized LangChain objects. The manifest is
    a dict with ``lc``, ``type``, ``id``, ``kwargs``. We extract the template
    string(s) without needing langchain_core installed.

    Supports:
    - ChatPromptTemplate: joins all message templates with newlines.
    - PromptTemplate: returns the single template string.
    - Fallback: JSON-dumps the manifest if the structure is unrecognized.
    """
    if not isinstance(manifest, dict):
        return json.dumps(manifest, indent=2, default=str)

    lc_id = manifest.get("id", [])
    kwargs = manifest.get("kwargs", {})

    # ChatPromptTemplate: ["langchain", "prompts", "chat", "ChatPromptTemplate"]
    # or similar — has a "messages" list.
    messages = kwargs.get("messages")
    if isinstance(messages, list):
        templates: list[str] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            msg_kwargs = msg.get("kwargs", {})
            # SystemMessagePromptTemplate / HumanMessagePromptTemplate etc.
            prompt = msg_kwargs.get("prompt")
            if isinstance(prompt, dict):
                t = prompt.get("kwargs", {}).get("template")
                if isinstance(t, str):
                    templates.append(t)
            # Some message formats store template directly
            elif isinstance(msg_kwargs.get("template"), str):
                templates.append(msg_kwargs["template"])
        if templates:
            return "\n".join(templates)

    # Plain PromptTemplate: ["langchain", "prompts", "prompt", "PromptTemplate"]
    template = kwargs.get("template")
    if isinstance(template, str):
        return template

    # Fallback: serialize the manifest so the user can inspect it.
    logger.warning("Unrecognized prompt manifest structure (id=%s)", lc_id)
    return json.dumps(manifest, indent=2, default=str)
