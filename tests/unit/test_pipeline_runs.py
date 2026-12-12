"""U-Tests: Laufprotokoll `pipeline_runs` (F-X.04, Q9, Q19e)."""

import re

import pandas as pd
import pytest
from sqlalchemy import text

from db.repositories.pipeline_runs import PipelineRunRepository

TS = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def _runs(engine):
    return pd.read_sql("SELECT * FROM pipeline_runs ORDER BY run_id", engine)


def test_start_and_finish(test_db):
    repo = PipelineRunRepository()
    run_id = repo.start("data")
    row = _runs(test_db).iloc[0]
    assert row["run_id"] == run_id and row["status"] == "running" and row["pipeline"] == "data"
    assert TS.match(row["started_at"]) and row["finished_at"] is None

    repo.finish(run_id, "success")
    row = _runs(test_db).iloc[0]
    assert row["status"] == "success" and TS.match(row["finished_at"])


def test_finish_only_running_runs(test_db):
    repo = PipelineRunRepository()
    run_id = repo.start("data")
    repo.finish(run_id, "failed")
    with pytest.raises(ValueError, match="Kein laufender Lauf"):
        repo.finish(run_id, "success")


def test_invalid_values_rejected(test_db):
    repo = PipelineRunRepository()
    with pytest.raises(ValueError):
        repo.start("dashboard")
    run_id = repo.start("forecast")
    with pytest.raises(ValueError):
        repo.finish(run_id, "running")


def test_check_constraints_in_schema(test_db):
    with pytest.raises(Exception):
        with test_db.begin() as conn:
            conn.execute(text(
                "INSERT INTO pipeline_runs (pipeline, started_at, status) "
                "VALUES ('data', '2026-01-01 00:00:00', 'done')"
            ))


def test_latest_success(test_db):
    repo = PipelineRunRepository()
    assert repo.latest_success() is None
    r1 = repo.start("data"); repo.finish(r1, "success")
    r2 = repo.start("forecast"); repo.finish(r2, "success")
    r3 = repo.start("data"); repo.finish(r3, "failed")
    repo.start("data")  # läuft noch
    assert repo.latest_success() == r2
    assert repo.latest_success("data") == r1
    assert repo.latest_success("forecast") == r2
