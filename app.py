import threading
import webbrowser

from dash import Dash


def create_app():
    from dashboard.layout import create_layout
    from dashboard.callbacks import register_market_callbacks
    from core.dashboard_adapter import DashboardAdapter
    from dashboard.styles.table_styles import PerformanceTableStyler

    app = Dash(
        __name__,
        suppress_callback_exceptions=True
    )
    app.title = "Financial Dashboard"
    app.layout = create_layout()

    register_market_callbacks(
        app,
        DashboardAdapter(),
        PerformanceTableStyler()
    )

    return app


def run(app, debug=True):

    def run_dash():
        app.run_server(
            debug=debug,
            use_reloader=False
        )
    dash_thread = threading.Thread(target=run_dash)
    dash_thread.start()
    webbrowser.open_new("http://127.0.0.1:8050/")


def main(debug=True):
    # Umgebung, Logging und Konfiguration erst beim Start, nicht beim Import (Q20h a).
    # Eine ungültige Konfiguration bricht vor dem Aufbau des Dashboards ab (Q20g b).
    from dotenv import load_dotenv
    from core.logging_config import setup_logging
    from config.settings import load_settings

    load_dotenv()
    setup_logging()
    load_settings()  # Übergabe an das Dashboard folgt mit AP 12

    app = create_app()
    run(app, debug=debug)


if __name__ == "__main__":
    main()
