"""Laufprotokoll `pipeline_runs` (F-X.04, Q9, Q19e)."""

from datetime import datetime, timezone

from sqlalchemy import text

from db.engine import get_engine

PIPELINES = ("data", "forecast")
FINAL_STATUSES = ("success", "failed")


def utc_now() -> str:
    """Aktueller Zeitpunkt in UTC als Text 'YYYY-MM-DD HH:MM:SS' (portabel)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class PipelineRunRepository:

    def start(self, pipeline: str) -> int:
        """Legt einen Lauf mit `status = 'running'` an und liefert die `run_id`."""
        if pipeline not in PIPELINES:
            raise ValueError(f"Unbekannte Pipeline {pipeline!r}, erlaubt: {', '.join(PIPELINES)}")
        with get_engine().begin() as conn:
            result = conn.execute(
                text(
                    "INSERT INTO pipeline_runs (pipeline, started_at, status) "
                    "VALUES (:pipeline, :started_at, 'running') RETURNING run_id"
                ),
                {"pipeline": pipeline, "started_at": utc_now()},
            )
            return int(result.scalar_one())

    def finish(self, run_id: int, status: str) -> None:
        """Schließt einen laufenden Lauf mit `success` oder `failed` ab und setzt `finished_at`."""
        if status not in FINAL_STATUSES:
            raise ValueError(f"Unbekannter Abschlussstatus {status!r}, erlaubt: {', '.join(FINAL_STATUSES)}")
        with get_engine().begin() as conn:
            result = conn.execute(
                text(
                    "UPDATE pipeline_runs SET status = :status, finished_at = :finished_at "
                    "WHERE run_id = :run_id AND status = 'running'"
                ),
                {"status": status, "finished_at": utc_now(), "run_id": run_id},
            )
            if result.rowcount != 1:
                raise ValueError(f"Kein laufender Lauf mit run_id {run_id}")

    def latest_success(self, pipeline: str | None = None) -> int | None:
        """`run_id` des letzten erfolgreichen Laufs (optional je Pipeline), sonst None."""
        sql = "SELECT MAX(run_id) FROM pipeline_runs WHERE status = 'success'"
        params = {}
        if pipeline is not None:
            sql += " AND pipeline = :pipeline"
            params["pipeline"] = pipeline
        with get_engine().connect() as conn:
            value = conn.execute(text(sql), params).scalar_one()
        return None if value is None else int(value)

    def latest_success_finished_at(self, pipeline: str) -> str | None:
        """`finished_at` (UTC-Text) des letzten erfolgreichen Laufs einer Pipeline, sonst None
        (Anzeige Datenstand, F-12.16, Q9a)."""
        with get_engine().connect() as conn:
            return conn.execute(text(
                "SELECT finished_at FROM pipeline_runs WHERE pipeline = :p AND status = 'success' "
                "ORDER BY run_id DESC LIMIT 1"), {"p": pipeline}).scalar()

    def latest_run(self, pipeline: str) -> tuple[int, str] | None:
        """Neuester Lauf einer Pipeline als (`run_id`, `status`), sonst None (M4)."""
        with get_engine().connect() as conn:
            row = conn.execute(text(
                "SELECT run_id, status FROM pipeline_runs WHERE pipeline = :p "
                "ORDER BY run_id DESC LIMIT 1"), {"p": pipeline}).fetchone()
        return None if row is None else (int(row[0]), row[1])
