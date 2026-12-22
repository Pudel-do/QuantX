"""AP 16 (F-X.09): Der Altcode aus `main` bleibt entfernt.

Prüft, dass die gelöschten Altmodule nicht zurückkehren, dass kein Projektmodul sie oder
die entfernten Altabhängigkeiten importiert und dass `core.logging_config` beim Import
keinen Nebeneffekt mehr hat. Ausgenommen sind die eingefrorenen Kopien in
`tests/regression/legacy/` (Referenzläufe) und dieser Test selbst.
"""

import ast
import importlib
import logging
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DELETED_PATHS = [
    "GetAndProcessData.py",
    "DataAnalysis.py",
    "ForecastModeling.py",
    "PortfolioConstruction.py",
    "RunPipeline.py",
    "Visualization.py",
    "core/file_adapter.py",
    "core/portfolio_generator.py",
    "core/legacy_models.py",
    "core/legacy_base_model.py",
    "dashboard/callbacks.py",
    "dashboard/layout_data.py",
    "db/connections.py",
    "scripts",
]

FORBIDDEN_MODULES = {
    "GetAndProcessData",
    "DataAnalysis",
    "ForecastModeling",
    "PortfolioConstruction",
    "RunPipeline",
    "Visualization",
    "core.file_adapter",
    "core.portfolio_generator",
    "core.legacy_models",
    "core.legacy_base_model",
    "dashboard.callbacks",
    "dashboard.layout_data",
    "db.connections",
    "scripts",
    # entfernte Altabhängigkeiten (requirements.txt)
    "alpha_vantage",
    "bs4",
    "pmdarima",
    "mttkinter",
    "matplotlib",
}

EXCLUDED_DIRS = {".venv", ".git", "__pycache__", "data", "features", "models", "notebooks"}
LEGACY_COPIES = PROJECT_ROOT / "tests" / "regression" / "legacy"


def _project_python_files() -> list[Path]:
    files = []
    for path in PROJECT_ROOT.rglob("*.py"):
        relative_parts = path.relative_to(PROJECT_ROOT).parts
        if EXCLUDED_DIRS.intersection(relative_parts):
            continue
        if LEGACY_COPIES in path.parents or path == Path(__file__).resolve():
            continue
        files.append(path)
    return files


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


def _is_forbidden(module: str) -> bool:
    return any(module == name or module.startswith(f"{name}.") for name in FORBIDDEN_MODULES)


@pytest.mark.parametrize("relative_path", DELETED_PATHS)
def test_legacy_file_is_removed(relative_path):
    assert not (PROJECT_ROOT / relative_path).exists()


def test_project_scan_covers_core_modules():
    scanned = {path.relative_to(PROJECT_ROOT).as_posix() for path in _project_python_files()}
    assert {"app.py", "core/finance_adapter.py", "misc/utils.py", "run_pipeline.py"} <= scanned
    assert not any(path.startswith("tests/regression/legacy/") for path in scanned)


def test_no_module_imports_legacy_code_or_removed_dependencies():
    violations = {
        path.relative_to(PROJECT_ROOT).as_posix(): sorted(
            module for module in _imported_modules(path) if _is_forbidden(module)
        )
        for path in _project_python_files()
    }
    assert {path: modules for path, modules in violations.items() if modules} == {}


def test_misc_utils_keeps_only_business_day_helper():
    import misc.utils as utils

    public = {name for name in vars(utils) if not name.startswith("_") and callable(getattr(utils, name))}
    assert public - {"datetime"} == {"get_last_business_day"}


def test_importing_logging_config_has_no_side_effect():
    import core.logging_config as logging_config

    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    try:
        root.handlers = []
        root.setLevel(logging.WARNING)
        importlib.reload(logging_config)
        assert root.handlers == []
        assert root.level == logging.WARNING

        logging_config.setup_logging()
        assert root.handlers
        assert root.level == logging.INFO
    finally:
        for handler in root.handlers:
            if handler not in saved_handlers:
                handler.close()
        root.handlers = saved_handlers
        root.setLevel(saved_level)
