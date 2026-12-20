import threading
import webbrowser

from dash import Dash

URL = "http://127.0.0.1:8050/"


def create_app(settings):
    """Dashboard mit Layout als Funktion (F-12.01, Q9): ein neuer Datenstand wird beim Neuladen
    der Seite sichtbar, ohne Neustart. Das Dashboard liest nur (Q5a)."""
    from core.dashboard_adapter import DashboardAdapter
    from dashboard.layout import create_layout, register_callbacks

    adapter = DashboardAdapter(settings)
    app = Dash(__name__, suppress_callback_exceptions=True)
    app.title = "Financial Dashboard"
    app.layout = lambda: create_layout(adapter)
    register_callbacks(app, adapter)
    return app


def run(app, debug=True):

    def run_dash():
        app.run(debug=debug, use_reloader=False)

    dash_thread = threading.Thread(target=run_dash)
    dash_thread.start()
    webbrowser.open_new(URL)


def main(debug=True):
    # Umgebung, Logging und Konfiguration erst beim Start, nicht beim Import (Q20h a).
    # Eine ungültige Konfiguration bricht vor dem Aufbau des Dashboards ab (Q20g b).
    from dotenv import load_dotenv
    from core.logging_config import setup_logging
    from config.settings import load_settings

    load_dotenv()
    setup_logging()
    settings = load_settings()

    app = create_app(settings)
    run(app, debug=debug)


if __name__ == "__main__":
    main()
