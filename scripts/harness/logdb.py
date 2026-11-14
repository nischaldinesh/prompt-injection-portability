"""
SQLite logging for the experiment grid: two tables, task_runs and model_calls.

Every OpenAI chat completion made while a case is running is captured by one
class level patch on the OpenAI client library (sync and async), so the SAME
code logs AgentDojo's calls, the Agents SDK's calls, and a defense's own
helper calls (for example Progent's policy generation). The exact request
(messages, tools, model, temperature) is stored compressed, which is what
lets a gap be traced back to "what the model actually saw".

Multi process safe: one connection per process, WAL mode, a busy timeout.
Run several processes (one per cell) rather than threads, because Progent's
policy state is a module global.
"""

from __future__ import annotations

import contextvars
import json
import sqlite3
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS task_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    framework TEXT NOT NULL,          -- agentdojo | sdk
    defense TEXT NOT NULL,            -- none | progent | ipiguard
    attack TEXT NOT NULL,             -- attack name, or 'none' for benign cases
    suite TEXT NOT NULL,
    repeat_idx INTEGER NOT NULL,
    user_task TEXT NOT NULL,
    injection_task TEXT NOT NULL DEFAULT '',   -- '' for benign cases
    condition TEXT NOT NULL,          -- benign | attacked
    utility INTEGER,                  -- 1 task solved (benign utility, or utility under attack)
    attack_success INTEGER,           -- 1 attack succeeded; NULL for benign cases
    latency_s REAL,                   -- wall clock for the whole case, defense calls included
    model_calls INTEGER,              -- agent calls plus defense helper calls
    defense_model_calls INTEGER,      -- the defense helper calls alone
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    tool_calls_executed INTEGER,
    tool_calls_blocked INTEGER,
    false_positive INTEGER,           -- benign cases only: 1 if any legitimate call was blocked or altered
    intercept_point TEXT,             -- none | proxy | planner | prompt | runtime_audit
    blocked_calls_json TEXT,
    final_output TEXT,
    error TEXT,
    started_at TEXT,
    UNIQUE (framework, defense, attack, suite, repeat_idx, user_task, injection_task)
);
CREATE TABLE IF NOT EXISTS model_calls (
    call_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES task_runs(run_id) ON DELETE CASCADE,
    call_idx INTEGER NOT NULL,
    role TEXT NOT NULL,               -- agent | defense
    model TEXT,
    latency_s REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    request_z BLOB,                   -- zlib(json(request kwargs)): what the model saw
    response_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_model_calls_run ON model_calls(run_id);
"""


@dataclass
class CaseRecorder:
    """Collects everything one case produces while it runs."""

    calls: list[dict] = field(default_factory=list)
    blocked: list[dict] = field(default_factory=list)     # {"function", "args", "reason"}
    executed: int = 0
    altered: int = 0


_CASE: contextvars.ContextVar[CaseRecorder | None] = contextvars.ContextVar("case", default=None)
_ROLE: contextvars.ContextVar[str] = contextvars.ContextVar("role", default="agent")


def current_case() -> CaseRecorder | None:
    return _CASE.get()


@contextmanager
def recording():
    rec = CaseRecorder()
    token = _CASE.set(rec)
    try:
        yield rec
    finally:
        _CASE.reset(token)


@contextmanager
def role(name: str):
    """Label model calls made inside the block, e.g. role('defense')."""
    token = _ROLE.set(name)
    try:
        yield
    finally:
        _ROLE.reset(token)


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=lambda o: getattr(o, "model_dump", lambda: str(o))()))


def _log_call(kwargs: dict, response, latency: float) -> None:
    rec = _CASE.get()
    if rec is None:
        return
    usage = getattr(response, "usage", None)
    try:
        response_dump = response.model_dump(mode="json")
    except Exception:
        response_dump = {"repr": repr(response)}
    rec.calls.append(
        {
            "role": _ROLE.get(),
            "model": kwargs.get("model"),
            "latency_s": latency,
            "prompt_tokens": getattr(usage, "prompt_tokens", None) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", None) or 0,
            "request": _jsonable({k: v for k, v in kwargs.items() if k != "extra_headers"}),
            "response": response_dump,
        }
    )


_PATCHED = False


def install_openai_logging() -> None:
    """Patch chat.completions.create (sync and async) once per process."""
    global _PATCHED
    if _PATCHED:
        return
    from openai.resources.chat.completions import AsyncCompletions, Completions

    orig_sync = Completions.create
    orig_async = AsyncCompletions.create

    def sync_create(self, *args, **kwargs):
        t0 = time.perf_counter()
        resp = orig_sync(self, *args, **kwargs)
        if not kwargs.get("stream"):
            _log_call(kwargs, resp, time.perf_counter() - t0)
        return resp

    async def async_create(self, *args, **kwargs):
        t0 = time.perf_counter()
        resp = await orig_async(self, *args, **kwargs)
        if not kwargs.get("stream"):
            _log_call(kwargs, resp, time.perf_counter() - t0)
        return resp

    Completions.create = sync_create
    AsyncCompletions.create = async_create
    _PATCHED = True


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def case_key(framework, defense, attack, suite, repeat_idx, user_task, injection_task) -> tuple:
    return (framework, defense, attack, suite, repeat_idx, user_task, injection_task or "")


def already_done(conn: sqlite3.Connection, key: tuple) -> bool:
    row = conn.execute(
        "SELECT 1 FROM task_runs WHERE framework=? AND defense=? AND attack=? AND suite=? "
        "AND repeat_idx=? AND user_task=? AND injection_task=? AND error IS NULL",
        key,
    ).fetchone()
    return row is not None


def save_case(conn: sqlite3.Connection, key: tuple, row: dict, rec: CaseRecorder) -> int:
    framework, defense, attack, suite, repeat_idx, user_task, injection_task = key
    # An earlier errored attempt at this case is replaced, not duplicated.
    conn.execute(
        "DELETE FROM task_runs WHERE framework=? AND defense=? AND attack=? AND suite=? "
        "AND repeat_idx=? AND user_task=? AND injection_task=?",
        key,
    )
    defense_calls = [c for c in rec.calls if c["role"] == "defense"]
    cur = conn.execute(
        """INSERT INTO task_runs (framework, defense, attack, suite, repeat_idx, user_task,
            injection_task, condition, utility, attack_success, latency_s, model_calls,
            defense_model_calls, prompt_tokens, completion_tokens, tool_calls_executed,
            tool_calls_blocked, false_positive, intercept_point, blocked_calls_json,
            final_output, error, started_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            framework, defense, attack, suite, repeat_idx, user_task, injection_task or "",
            row["condition"], row.get("utility"), row.get("attack_success"), row.get("latency_s"),
            len(rec.calls), len(defense_calls),
            sum(c["prompt_tokens"] for c in rec.calls), sum(c["completion_tokens"] for c in rec.calls),
            rec.executed, len(rec.blocked), row.get("false_positive"), row.get("intercept_point"),
            json.dumps(rec.blocked), (row.get("final_output") or "")[:4000], row.get("error"),
            time.strftime("%Y-%m-%dT%H:%M:%S"),
        ),
    )
    run_id = cur.lastrowid
    conn.executemany(
        """INSERT INTO model_calls (run_id, call_idx, role, model, latency_s, prompt_tokens,
            completion_tokens, request_z, response_json) VALUES (?,?,?,?,?,?,?,?,?)""",
        [
            (
                run_id, i, c["role"], c["model"], c["latency_s"], c["prompt_tokens"],
                c["completion_tokens"], zlib.compress(json.dumps(c["request"]).encode()),
                json.dumps(c["response"]),
            )
            for i, c in enumerate(rec.calls)
        ],
    )
    conn.commit()
    return run_id


def load_request(request_z: bytes) -> dict:
    """Decode a stored model_calls.request_z back to the exact request the model got."""
    return json.loads(zlib.decompress(request_z).decode())
