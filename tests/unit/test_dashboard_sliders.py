"""U-Tests AP 12: Zeitraumregler mit UTC-Umrechnung (F-12.03, Q20f, Befund 9.7)."""

import pandas as pd
import pytest

from dashboard.components.sliders import (DAY_SECONDS, date_to_ts, is_at_data_edge, slider_config,
                                          slider_dates, ts_to_date)
from tests.unit.test_dashboard_adapter import run_in_timezone


@pytest.mark.parametrize("day", ["2020-01-01", "2024-02-29", "2024-03-31", "2024-10-27", "2026-12-20"])
def test_round_trip_date_timestamp_date(day):
    assert ts_to_date(date_to_ts(day)) == day


def test_timestamp_is_midnight_utc_for_all_input_types():
    expected = int(pd.Timestamp("2024-03-01", tz="UTC").timestamp())
    assert date_to_ts("2024-03-01") == expected
    assert date_to_ts(pd.Timestamp("2024-03-01 15:30")) == expected
    assert date_to_ts(pd.Timestamp("2024-03-01 00:30", tz="Europe/Berlin")) == expected - DAY_SECONDS


def test_round_trip_west_of_utc():
    """In UTC-5 verschiebt `datetime.fromtimestamp` (alte Umrechnung) das Datum um einen Tag,
    die UTC-Umrechnung nicht. Der erste Wert belegt, dass die Zeitzone im Unterprozess wirkt."""
    code = ("from datetime import datetime; "
            "from dashboard.components.sliders import date_to_ts, ts_to_date; "
            "ts = date_to_ts('2024-03-01'); "
            "print(datetime.fromtimestamp(ts).strftime('%Y-%m-%d'), ts_to_date(ts))")
    assert run_in_timezone("EST5EDT", code) == "2024-02-29 2024-03-01"


def test_slider_config_full_range_and_year_marks():
    cfg = slider_config(("2020-03-02", "2022-06-30"))
    lo, hi = date_to_ts("2020-03-02"), date_to_ts("2022-06-30")
    assert (cfg["min"], cfg["max"], cfg["value"], cfg["step"]) == (lo, hi, [lo, hi], DAY_SECONDS)
    assert list(cfg["marks"].values()) == ["2021", "2022"]  # 2020-01-01 liegt vor dem Bereich
    assert not cfg["disabled"]
    assert slider_dates(cfg["value"]) == ("2020-03-02", "2022-06-30")


def test_slider_config_without_data_is_disabled():
    assert slider_config(None)["disabled"] is True


def test_is_at_data_edge():
    date_range = ("2020-01-02", "2024-12-30")
    end = date_to_ts("2024-12-30")
    assert is_at_data_edge([0, end], date_range)
    assert not is_at_data_edge([0, end - DAY_SECONDS], date_range)
    assert not is_at_data_edge([0, end], None)
