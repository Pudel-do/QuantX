"""Gleichzeitige Figurenerzeugung (Befund der Abnahme Phase 8, 2026-12-22).

plotly express liest die prozessweit geteilte Standardvorlage und legt deren Unterobjekte
(z. B. `template.data.bar`) beim ersten Zugriff ohne Sperre an (`BasePlotlyType.__getitem__`).
Laufen zwei Callbacks des threaded Dash-Servers gleichzeitig hinein, überschreibt einer die Liste
des anderen → `ValueError: Invalid value`. `dashboard/figures.py` serialisiert deshalb alle
Aufrufe von plotly express.

Nachstellung: frische Kopie der Standardvorlage (Unterobjekte noch nicht angelegt), kurzes
Thread-Wechselintervall, mehrere Threads rufen gleichzeitig die beiden Balkenfiguren der
Technical-Sektion auf, mehrere Runden mit jeweils neuer Vorlage.
"""

import sys
import threading

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest

from dashboard.figures import fundamentals_figure, stock_infos_figure

THREADS = 8
ROUNDS = 5


@pytest.fixture
def switch_often():
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(previous)


def stock_infos():
    return pd.DataFrame({"label": ["A", "B", "A", "B"], "value": [10.0, 12.0, 9.0, 11.0],
                         "measure": ["trailingPE", "trailingPE", "forwardPE", "forwardPE"],
                         "as_of_date": ["2026-12-21"] * 4})


def fundamentals():
    return pd.DataFrame({"netIncome": [1.0, 2.0], "revenue": [3.0, 4.0]},
                        index=pd.Index(["2024-12-31", "2025-12-31"], name="report_date"))


def install_fresh_default_template(round_no):
    """Neue Vorlage wie nach dem Nachladen beim Prozessstart: geladen, Unterobjekte nicht angelegt.

    Wie `TemplatesConfig.__getitem__` beim ersten Zugriff wird sie ohne Prüfung direkt in
    `_templates` abgelegt; `pio.templates[name] = …` würde sie prüfen und kopieren und dabei die
    Unterobjekte schon anlegen (dann gäbe es nichts nachzustellen).
    """
    name = f"quantx_thread_test_{round_no}"
    source = pio.templates["plotly"].to_plotly_json()
    pio.templates._templates[name] = go.layout.Template(source, _validate=False)
    pio.templates.default = name
    return name


def test_concurrent_px_figures_do_not_fail(switch_often):
    errors, installed = [], []
    original_default = pio.templates.default
    try:
        for round_no in range(ROUNDS):
            installed.append(install_fresh_default_template(round_no))
            barrier = threading.Barrier(THREADS)

            def work(index):
                barrier.wait()
                try:
                    if index % 2:
                        fundamentals_figure(fundamentals(), "A")
                    else:
                        stock_infos_figure(stock_infos())
                except Exception as exc:  # noqa: BLE001 – jeder Fehler zählt
                    errors.append(f"Runde {round_no}: {type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=work, args=(i,)) for i in range(THREADS)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        pio.templates.default = original_default
        for name in installed:
            pio.templates._templates.pop(name, None)
    assert errors == []


def test_figures_unchanged_by_lock():
    fig = stock_infos_figure(stock_infos())
    assert [trace.name for trace in fig.data] == ["trailingPE", "forwardPE"]
    assert fig.layout.barmode == "group"
    assert fig.layout.title.text == "Stock Infos"
