import os
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import warnings
import logging
from core import logging_config
from alpha_vantage.fundamentaldata import FundamentalData
from datetime import datetime
from bs4 import BeautifulSoup
from misc.utils import *

FMP_BASE_URL = "https://financialmodelingprep.com/stable"
FMP_API_KEY_VAR = "API_KEY_FMP"
FMP_TIMEOUT_SECONDS = 30


class FmpRequestError(Exception):
    """Verbindungsfehler beim FMP-Abruf; Meldung ohne URL und API-Key."""


class FinanceAdapter:
    def __init__(self, tick):
        self.tick = tick
        self.fx_config = read_json("exchange_rates.json")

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

    def get_last_quote(self):
        actual_date = datetime.now()
        actual_business_date = get_business_day(date=actual_date)
        quotes = self._download_data(
            ticker=self.tick,
            start=actual_business_date,
            end=None
        )
        if quotes.empty:
            logging.warning(f"No actual quote data available for ticker {self.tick}")
            actual_business_date = pd.Timestamp(actual_business_date)
            previous_business_date = actual_business_date - pd.offsets.BDay(1)
            previous_business_date = previous_business_date.strftime(format="%Y-%m-%d")
            quotes = self._download_data(
                ticker=self.tick,
                start=previous_business_date,
                end=None
        )
        elif len(quotes) > 1:
            logging.warning(f"Multiple quote data available for ticker {self.tick}")
            quotes = quotes.iloc[-1, :]
        else:
            pass
        try:
            currency = yf.Ticker(self.tick).info["currency"]
        except KeyError:
            logging.error(f"Currency information error for ticker {self.tick}")
            return quotes
        base_currency = self.fx_config["base_currency"]
        if not currency == base_currency:
            quotes = self._quote_converter(quotes, currency)
        return quotes
    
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
    
    def get_company_name(self):
        """Function returns company name for given tick

        :return: Company name
        :rtype: String
        """
        tick_info = yf.Ticker(self.tick).info
        name = tick_info["shortName"]
        name = " ".join(name.split())
        return name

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
        
    def _fundamental_converter(self, fd_list):
        """Converts fundamental data values to defined base currency. 
        Fundamental data values for conversion refers to all integer data values. 
        All other fundamental data is adopted from raw value

        :param fd_list: List containing fundamental data for selected perido
        :type fd_list: List
        :return: Converted fundamental data to base currency
        :rtype: List
        """
        fd_list_converted = []
        for item in fd_list:
            fx_ticker_mapping = self.fx_config["currency_ticker"]
            currency = item["reportedCurrency"]
            fd_start_date = get_business_day(item["date"])
            fd_end_date = pd.to_datetime(fd_start_date)
            fd_end_date = fd_end_date + pd.offsets.BDay(1)
            fd_end_date = fd_end_date.strftime(format="%Y-%m-%d")
            try:
                fx_ticker = fx_ticker_mapping[currency]
                try:
                    fx_rate = self._download_data(
                        ticker=fx_ticker,
                        start=fd_start_date,
                        end=fd_end_date
                    )
                    converter = float(fx_rate["Close"].values)
                except KeyError:
                    logging.error(f"Exchange rate download failed for {fx_ticker}")
            except KeyError:
                logging.warning(f"Ticker {currency} not in config file")
                converter = 1
            fd_dict = {
                key: value * converter if isinstance(value, int) \
                    and not currency == self.fx_config["base_currency"] \
                    else value for key, value in item.items()
                    }
            fd_list_converted.append(fd_dict)
        return fd_list_converted


    def _quote_converter(self, data, currency):
        """Function converts stock quote data to base currency. 
        Volume columns remains unchanged.

        :param data: Minimum, maximum, open, close, adjusted close and volume stock data
        :type data: Dataframe
        :param currency: Currency from stock for fx ticker mapping
        :type currency: String
        :return: Converted stock quote data to base currency
        :rtype: Dataframe
        """
        fx_ticker_mapping = self.fx_config["currency_ticker"]
        try:    
            fx_ticker = fx_ticker_mapping[currency]
            try:
                if len(data) > 1:
                    start = data.index[0]
                    end = data.index[-1]
                    fx_rate = self._download_data(
                        ticker=fx_ticker,
                        start=start,
                        end=end
                    )["Close"]
                    converter = pd.DataFrame(index=data.index)
                    converter = converter.join(fx_rate)
                    converter = converter.ffill()
                    converter = np.array(converter).flatten()
                else:
                    start = data.index[0]
                    start = start.strftime(format="%Y-%m-%d")
                    fx_rate = self._download_data(
                        ticker=fx_ticker,
                        start=start,
                        end=None
                    )["Close"] 
                    converter = fx_rate.iloc[0]
            except KeyError:
                logging.error(f"Exchange rate download failed for {fx_ticker}")
        except KeyError:
            logging.warning(f"Ticker {currency} not in config file")
            converter = np.ones(shape=(len(data), ))

        gen = (col for col in data.columns if not col == "Volume")
        for col in gen:
            data[col] = data[col] * converter
        return data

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
    