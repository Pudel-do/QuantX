"""Externe Quellen (Yahoo Finance, Financial Modeling Prep): nur Abruf, keine Umrechnung (Q3).

Seit AP 16 (F-X.09) ohne die abgelösten Teile: Live-Kurs `get_last_quote` (F-02.03, A-08),
`get_company_name` (→ `assets.short_name`), `_quote_converter`/`_fundamental_converter`
(→ `process_prices`/`process_fundamentals` über `fx_rates`) und die ungenutzten Importe
`alpha_vantage`/`bs4`.
"""

import logging
import os

import pandas as pd
import requests
import yfinance as yf

from misc.utils import get_last_business_day

FMP_BASE_URL = "https://financialmodelingprep.com/stable"
FMP_API_KEY_VAR = "API_KEY_FMP"
FMP_TIMEOUT_SECONDS = 30


class FmpRequestError(Exception):
    """Verbindungsfehler beim FMP-Abruf; Meldung ohne URL und API-Key."""


class FinanceAdapter:
    def __init__(self, tick):
        self.tick = tick

    def get_trade_data(self, start):
        """Kurs- und Volumendaten eines Tickers von Yahoo Finance in
        Originalwährung (F-02.01, Q3): ohne Umrechnung und ohne `.info`.
        Die Währung steht in `assets.currency` (AP 03).

        Ende wie bisher: bis einschließlich des letzten Werktags vor heute
        (`end` ist bei `yf.download` exklusiv).

        :param start: Startdatum des Abrufs (`base_start`)
        :type start: String
        :return: Yahoo-Spalten (`Open`, `High`, `Low`, `Close`, `Adj Close`,
            `Volume`), Index = Datum; leer, wenn Yahoo nichts liefert
        :rtype: Dataframe
        """
        last_bday = get_last_business_day()
        end = pd.to_datetime(last_bday) + pd.offsets.BDay(1)
        return self._download_data(
            ticker=self.tick,
            start=start,
            end=end
        )
    
    def get_fx_history(self, start):
        """Wechselkurse eines FX-Tickers (z. B. `CHFEUR=X`) von Yahoo Finance
        (F-02.02, Q18h): Schlusskurs ab `start` bis heute, ohne Umrechnung.

        :param start: Startdatum des Abrufs
        :return: Schlusskurse, Index = Datum; leer, wenn Yahoo nichts liefert
        :rtype: Series
        """
        data = self._download_data(ticker=self.tick, start=start, end=None)
        if data.empty or "Close" not in data.columns:
            return pd.Series(dtype=float)
        return data["Close"]

    def get_stock_infos(self):
        """Function extracts set of actual stock information

        :return: Actual stock information
        :rtype: Dictionary
        """
        stock_infos = yf.Ticker(self.tick).info
        return stock_infos
    
    def get_fundamental(self, fd_kpi):
        """Fundamentaldaten eines FMP-Endpunkts in Berichtswährung (F-14.01, Q3):
        unveränderte Antwort, ohne Umrechnung (diese erfolgt in `pipeline/process_fundamentals.py` über `fx_rates`).

        :param fd_kpi: FMP-Endpunkt aus `constant.json["fundamentals"]`
        :type fd_kpi: String
        :return: Datensätze der Antwort (je Berichtsperiode ein Dict); leer,
            wenn FMP nichts liefert
        :rtype: List
        :raises FmpRequestError: Verbindungsfehler, ohne URL und API-Key
        """
        return self._establish_fmb_connection(fd_kpi=fd_kpi)

    @staticmethod
    def has_fmp_api_key():
        """True, wenn der FMP-API-Key in der Umgebung gesetzt ist (Wert wird nie ausgegeben)."""
        return bool(os.getenv(FMP_API_KEY_VAR))

    @staticmethod
    def mask_secret(message):
        """Ersetzt den FMP-API-Key in einem Text durch *** (CLAUDE.md §7)."""
        api_key = os.getenv(FMP_API_KEY_VAR)
        message = str(message)
        return message.replace(api_key, "***") if api_key else message
    
    def _establish_fmb_connection(self, fd_kpi):
        """Abruf eines FMP-Endpunkts (jährlich, ohne `period`-Parameter, Q10a).

        - Status ≠ 200 (z. B. 402 für nicht abgedeckte Ticker) oder eine Antwort,
          die keine Liste ist (Fehlermeldung als Objekt) → protokolliert, leere Liste.
        - Verbindungsfehler → `FmpRequestError` ohne URL; der API-Key steht nie
          in Meldungen (CLAUDE.md §7).

        :param fd_kpi: FMP-Endpunkt
        :type fd_kpi: String
        :return: Datensätze der Antwort
        :rtype: List
        """
        try:
            response = requests.get(
                f"{FMP_BASE_URL}/{fd_kpi}",
                params={"symbol": self.tick, "apikey": os.getenv(FMP_API_KEY_VAR)},
                timeout=FMP_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise FmpRequestError(
                f"FMP request {fd_kpi} for {self.tick} failed: {type(exc).__name__}"
            ) from None
        if response.status_code != 200:
            logging.warning(
                f"FMP request {fd_kpi} for {self.tick} returned status {response.status_code}"
            )
            return []
        try:
            body = response.json()
        except ValueError:
            logging.warning(f"FMP request {fd_kpi} for {self.tick} returned no JSON")
            return []
        if not isinstance(body, list):
            message = self.mask_secret(body)[:200]
            logging.warning(f"FMP request {fd_kpi} for {self.tick} returned no data: {message}")
            return []
        return body

    def _download_data(self, ticker, start, end):
        """Einzelabruf eines Tickers mit einstufigen Spalten; `end=None` = bis heute.
        Eine leere Antwort ergibt ein leeres DataFrame (keine Ausnahme)."""
        data = yf.download(
            tickers=ticker,
            start=start,
            end=end,
            progress=False,
            interval="1d",
            ignore_tz=True,
            auto_adjust=False,
            multi_level_index=False
        )
        if data is None:
            return pd.DataFrame()
        return data
    