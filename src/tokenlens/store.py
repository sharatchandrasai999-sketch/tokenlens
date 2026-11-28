"""Persistence for the API (Phase 5): one SQLite table, stdlib only.

Every pipeline result is stored with its full payload (prompt, model,
tokens, cost, guard, verification, audit trail) and its review state.
Postgres is a one-file swap (see ADR-009); nothing else in the codebase
knows which database this is.

Review semantics (ADR-010): approving a review *proceeds as the
system proposed* — a cache-ambiguity review serves the cached answer
(status becomes "cached", the estimated cost is saved); a
verification-failure review records the spend (status becomes "ok",
the cost is booked). Denying closes the review without proceeding:
no call, no spend, no cache write. A review can be decided exactly
once; a second decision is an error the API reports as 409.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

from .models import PipelineResult

_COLUMNS = (
    "request_id TEXT PRIMARY KEY",
    "status TEXT NOT NULL",
    "model TEXT NOT NULL",
    "task TEXT NOT NULL",
    "prompt TEXT NOT NULL",
    "input_tokens INTEGER NOT NULL",
    "output_tokens INTEGER NOT NULL",
    "cost_usd TEXT NOT NULL",
    "saved_usd TEXT NOT NULL",
    "estimated_cost_usd TEXT NOT NULL",
    "cache_hit INTEGER NOT NULL",
    "cache_similarity REAL",
    "complexity REAL",
    "latency_ms REAL NOT NULL",
    "guard_decision TEXT NOT NULL",
    "guard_reason TEXT NOT NULL",
    "review_reason TEXT NOT NULL",
    "pending_action TEXT",
    "response TEXT",
    "audit_trail TEXT NOT NULL",
    "verification TEXT",
    "created_at TEXT NOT NULL",
    "reviewed_by TEXT",
    "review_note TEXT",
    "reviewed_at TEXT",
    "review_decision TEXT",
)


class RequestStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The API serves sync endpoints from a thread pool, so the
        # connection must be usable across threads. A reentrant lock
        # serialises access (apply_review reads via get()).
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"CREATE TABLE IF NOT EXISTS requests ({', '.join(_COLUMNS)})")
        self._conn.commit()

    # -- writes ------------------------------------------------------------
    def save(self, result: PipelineResult, prompt: str, task: str) -> None:

        with self._lock:
            self._save_locked(result, prompt, task)

    def _save_locked(self, result: PipelineResult, prompt: str, task: str) -> None:
        from datetime import datetime, timezone

        self._conn.execute(
            "INSERT OR REPLACE INTO requests VALUES (" + ", ".join("?" * len(_COLUMNS)) + ")",
            (
                result.request_id,
                result.status,
                result.model,
                task,
                prompt,
                result.input_tokens,
                result.output_tokens,
                str(result.cost_usd),
                str(result.saved_usd),
                str(result.estimated_cost_usd),
                int(result.cache_hit),
                result.cache_similarity,
                result.complexity,
                result.latency_ms,
                result.guard.decision,
                result.guard.reason,
                result.reason,
                result.pending_action,
                result.response,
                json.dumps(result.audit_trail),
                result.verification.model_dump_json() if result.verification else None,
                datetime.now(timezone.utc).isoformat(),
                None,
                None,
                None,
                "pending" if result.status == "needs_human_review" else None,
            ),
        )
        self._conn.commit()

    def apply_review(
        self, request_id: str, *, decision: str, reviewer: str, note: str = ""
    ) -> dict[str, Any] | None:
        """Decide a pending review. Returns the updated row, or None if
        the request does not exist. Raises ValueError if it is not
        pending review (already decided, or never was in review).
        """

        with self._lock:
            return self._apply_review_locked(
                request_id, decision=decision, reviewer=reviewer, note=note
            )

    def _apply_review_locked(
        self, request_id: str, *, decision: str, reviewer: str, note: str = ""
    ) -> dict[str, Any] | None:
        from datetime import datetime, timezone

        row = self.get(request_id)
        if row is None:
            return None
        if row["status"] != "needs_human_review" or row["review_decision"] != "pending":
            raise ValueError(
                f"request {request_id} is not pending review "
                f"(status={row['status']}, review={row['review_decision']})"
            )
        if decision not in ("approve", "deny"):
            raise ValueError(f"decision must be approve or deny, got {decision!r}")
        now = datetime.now(timezone.utc).isoformat()
        if decision == "approve":
            if row["pending_action"] == "serve_cached":
                new_status, new_cost, new_saved = (
                    "cached",
                    "0",
                    row["estimated_cost_usd"],
                )
            elif row["pending_action"] == "record_spend":
                new_status, new_cost, new_saved = "ok", row["cost_usd"], "0"
            else:  # nothing to proceed with (e.g. unknown model): deny in effect
                new_status, new_cost, new_saved = (
                    row["status"],
                    row["cost_usd"],
                    row["saved_usd"],
                )
        else:
            new_status, new_cost, new_saved = (
                row["status"],
                row["cost_usd"],
                row["saved_usd"],
            )
        self._conn.execute(
            "UPDATE requests SET status=?, cost_usd=?, saved_usd=?, "
            "reviewed_by=?, review_note=?, reviewed_at=?, review_decision=? "
            "WHERE request_id=?",
            (
                new_status,
                new_cost,
                new_saved,
                reviewer,
                note,
                now,
                "approved" if decision == "approve" else "denied",
                request_id,
            ),
        )
        self._conn.commit()
        updated = self.get(request_id)
        assert updated is not None
        return updated

    # -- reads -------------------------------------------------------------
    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["audit_trail"] = json.loads(d["audit_trail"])
        d["verification"] = json.loads(d["verification"]) if d["verification"] else None
        return d

    def get(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM requests WHERE request_id=?", (request_id,)
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def list_requests(self, *, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return self._list_requests_locked(limit=limit, status=status)

    def _list_requests_locked(
        self, *, limit: int = 50, status: str | None = None
    ) -> list[dict[str, Any]]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM requests WHERE status=? ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM requests ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def review_queue(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM requests WHERE status='needs_human_review' "
                "AND review_decision='pending' ORDER BY created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            return self._metrics_locked()

    def _metrics_locked(self) -> dict[str, Any]:
        rows = self._conn.execute(
            "SELECT status, cost_usd, saved_usd, latency_ms, cache_hit FROM requests"
        ).fetchall()
        by_status: dict[str, int] = {}
        total_cost = Decimal("0")
        total_saved = Decimal("0")
        hits = 0
        latencies: list[float] = []
        for r in rows:
            by_status[r["status"]] = by_status.get(r["status"], 0) + 1
            total_cost += Decimal(r["cost_usd"])
            total_saved += Decimal(r["saved_usd"])
            hits += int(r["cache_hit"])
            latencies.append(float(r["latency_ms"]))
        pending = self._conn.execute(
            "SELECT COUNT(*) FROM requests WHERE status='needs_human_review' "
            "AND review_decision='pending'"
        ).fetchone()[0]
        return {
            "total_requests": len(rows),
            "by_status": by_status,
            "total_cost_usd": str(total_cost),
            "total_saved_usd": str(total_saved),
            "cache_hits": hits,
            "cache_hit_rate": round(hits / len(rows), 3) if rows else 0,
            "reviews_pending": pending,
            "latency_p50_ms": round(statistics.median(latencies), 3) if latencies else 0,
            "latency_p95_ms": (
                round(statistics.quantiles(latencies, n=100, method="inclusive")[94], 3)
                if len(latencies) >= 2
                else (round(latencies[0], 3) if latencies else 0)
            ),
        }

    def prometheus(self) -> str:
        m = self.metrics()
        lines = ["# HELP tokenlens_requests_total Requests by pipeline status"]
        lines.append("# TYPE tokenlens_requests_total gauge")
        for status, count in sorted(m["by_status"].items()):
            lines.append(f'tokenlens_requests_total{{status="{status}"}} {count}')
        lines.append("# HELP tokenlens_cost_usd_total Total spend recorded")
        lines.append("# TYPE tokenlens_cost_usd_total gauge")
        lines.append(f"tokenlens_cost_usd_total {m['total_cost_usd']}")
        lines.append("# HELP tokenlens_saved_usd_total Total spend avoided via cache")
        lines.append("# TYPE tokenlens_saved_usd_total gauge")
        lines.append(f"tokenlens_saved_usd_total {m['total_saved_usd']}")
        lines.append("# HELP tokenlens_reviews_pending Requests awaiting human review")
        lines.append("# TYPE tokenlens_reviews_pending gauge")
        lines.append(f"tokenlens_reviews_pending {m['reviews_pending']}")
        lines.append("# HELP tokenlens_latency_p95_ms p95 request latency in ms")
        lines.append("# TYPE tokenlens_latency_p95_ms gauge")
        lines.append(f"tokenlens_latency_p95_ms {m['latency_p95_ms']}")
        return "\n".join(lines) + "\n"

    def close(self) -> None:
        self._conn.close()
