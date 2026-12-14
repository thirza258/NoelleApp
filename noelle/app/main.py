"""Desktop entry point (task T-101)."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from noelle import APP_ID, APP_NAME, __version__, logging_setup, paths
from noelle.config import get_settings
from noelle.app.i18n import tr


def _configure_logging() -> None:
    logging_setup.configure_desktop_logging(get_settings())
    _install_excepthook()


def _install_excepthook() -> None:
    """Exceptions raised inside Qt slots would otherwise only reach a console the GUI build lacks."""
    log = logging.getLogger("noelle")

    def hook(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        log.critical("Unhandled exception", exc_info=(exc_type, exc, tb),  # type: ignore[arg-type]
                     extra={"noelle_code": "NOELLE-UI-001"})
        sys.__excepthook__(exc_type, exc, tb)  # type: ignore[arg-type]

    if sys.excepthook is not hook:
        sys.excepthook = hook


def _install_reliability_hooks() -> None:
    """Thread/unraisable/fault/Qt-message hooks (see noelle.logging_setup); never fatal.

    ``sys.excepthook`` stays with :func:`_install_excepthook` so a crash is logged once.
    """
    try:
        logging_setup.install_desktop_hooks(sys_excepthook=False)
    except Exception:  # noqa: BLE001
        logging.getLogger("noelle").exception("could not install the crash-reporting hooks")


def _sweep_orphaned_processes() -> None:
    """Kill helper processes (llama-server, voice bridges) a crashed runtime left behind."""
    try:
        from noelle.runtime import children
    except ImportError:
        return
    try:
        killed = children.sweep_orphans()
    except Exception:  # noqa: BLE001
        logging.getLogger("noelle").exception("orphaned process sweep failed")
        return
    if killed:
        logging.getLogger("noelle").warning("stopped %d orphaned runtime helper process(es)", len(killed))


def _startup_failure_text(exc: BaseException) -> str:
    """A plain explanation for the data problems that stop start-up (nothing was changed or deleted)."""
    import sqlite3

    name = type(exc).__name__
    if name.endswith("SchemaTooNew") or getattr(exc, "code", None) == "SCHEMA_TOO_NEW":
        return tr("main.schema_too_new",
                  "{error}\n\nThis data was written by a newer version of Noelle. Install that version again, or "
                  "point NOELLE_HOME at a different folder. Nothing was changed.\n\nData folder: {home}",
                  error=exc, home=paths.home())
    if isinstance(exc, sqlite3.OperationalError):
        return tr("main.database_open_failed",
                  "Noelle could not open its database: {error}.\n\nAnother copy of Noelle may still be running, "
                  "or the data folder is read-only or full. Close other copies, check free space and "
                  "permissions, then start Noelle again. Nothing was changed.\n\nData folder: {home}",
                  error=exc, home=paths.home())
    return tr("main.could_not_start",
              "Noelle could not start: {error}\n\nThe details are in {logs}. Nothing was deleted.",
              error=exc, logs=paths.logs_dir())


def _install_resource_monitor(ctx: object) -> None:
    """RSS/VRAM history and leak heuristics fed by hardware telemetry (before ``hardware.start``)."""
    try:
        from noelle.app.services import resource_monitor

        resource_monitor.install(ctx)
    except Exception:  # noqa: BLE001 - diagnostics must never stop the app
        logging.getLogger("noelle").exception("could not start the resource monitor")


def _apply_environment() -> None:
    """Must run before huggingface_hub is imported: it reads HF_HOME at import time."""
    settings = get_settings()
    hf_home = settings.get("storage.hf_home")
    if hf_home:
        os.environ["HF_HOME"] = str(hf_home)
        os.environ.pop("HF_HUB_CACHE", None)
    endpoint = settings.get("hub.endpoint")
    if endpoint:
        os.environ["HF_ENDPOINT"] = str(endpoint)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def build_context():  # noqa: ANN201 - returns AppContext
    from noelle.app.context import AppContext
    from noelle.app.ipc.runtime_client import RuntimeClient
    from noelle.app.services.download_manager import DownloadManager
    from noelle.app.services.hardware_manager import HardwareManager
    from noelle.app.services.hf_client import HFClient
    from noelle.app.services.model_registry import get_registry
    from noelle.app.services.server_manager import ServerManager
    from noelle.app.services.task_manager import TaskManager

    from noelle.app import i18n

    settings = get_settings()
    i18n.set_language(settings.get("ui.language"))
    registry = get_registry()
    runtime = RuntimeClient(settings)
    # Workflow nodes and the evaluation labs resolve providers through the global registry.
    # Register the real worker-backed provider here so they never fall back to an unconnected one.
    from noelle.providers.local_provider import LocalProvider
    from noelle.providers.registry import register_provider

    register_provider(LocalProvider(runtime_client=runtime))
    hardware = HardwareManager(runtime, settings=settings)
    downloads = DownloadManager(settings, registry)
    server = ServerManager(settings, runtime)
    training = None
    try:
        from noelle.training.manager import TrainingManager

        training = TrainingManager(settings, registry)
    except Exception:  # noqa: BLE001 - a damaged training store must not stop the app from starting
        logging.getLogger("noelle").exception("Training Studio is unavailable: its data could not be opened")
    tasks = TaskManager(settings)
    return AppContext(settings=settings, registry=registry, hf=HFClient(settings.get("hub.endpoint")),
                      runtime=runtime, hardware=hardware, downloads=downloads, server=server, training=training,
                      tasks=tasks)


def _clean_stale_token_handoffs() -> None:
    """Remove installer hand-over files left behind if Setup or the import process was killed."""
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return
    folder = Path(appdata) / "Noelle"
    try:
        entries = list(folder.glob("pending-hf-token-*.txt"))
    except OSError:
        return
    for entry in entries:
        try:
            entry.unlink()
            logging.getLogger("noelle").info("Removed a stale installer token hand-over file.")
        except OSError:
            pass


def _prepare_storage() -> OSError | None:
    """Create the data directories; return the error instead of crashing before any UI exists."""
    try:
        paths.ensure_dirs()
    except OSError as exc:
        return exc
    try:
        _configure_logging()
    except OSError as exc:  # e.g. a full disk: the app can still run, but say so on stderr
        print(f"Noelle could not open its log file: {exc}", file=sys.stderr)
    _clean_stale_token_handoffs()
    return None


def run(argv: list[str] | None = None) -> int:
    from PySide6.QtCore import QCoreApplication, Qt, QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication, QMessageBox

    from noelle.app import i18n, icons, theme

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    QCoreApplication.setOrganizationName(APP_NAME)
    QCoreApplication.setApplicationName(APP_NAME)
    QCoreApplication.setApplicationVersion(__version__)
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication([sys.argv[0], *(argv or [])])
    app.setDesktopFileName(APP_ID)
    app.setWindowIcon(icons.app_icon())
    theme.apply(app)
    # Messages shown before the settings are readable follow the system language.
    i18n.set_language(None)
    i18n.install_qt_translators(app)

    problem = _prepare_storage()
    if problem is not None:
        QMessageBox.critical(
            None, tr("main.noelle_cannot_start", "Noelle cannot start"),
            tr("main.noelle_could_not_create_its", "Noelle could not create its data folder at {home}.\n\n{problem}\n\nCheck the folder permissions or set the NOELLE_HOME environment variable to a writable folder.", home=paths.home(), problem=problem))
        return 1
    _apply_environment()
    logging.getLogger("noelle").info(
        "Noelle %s starting (python %s, frozen=%s, home=%s, logs=%s)",
        __version__, sys.version.split()[0], getattr(sys, "frozen", False), paths.home(), paths.logs_dir())

    _install_reliability_hooks()
    _sweep_orphaned_processes()
    try:
        ctx = build_context()
    except Exception as exc:  # noqa: BLE001 - explain it instead of a crash with no window
        logging.getLogger("noelle").critical("Noelle could not open its data", exc_info=True)
        QMessageBox.critical(None, tr("main.noelle_cannot_start", "Noelle cannot start"), _startup_failure_text(exc))
        return 1
    _install_resource_monitor(ctx)
    # build_context() applied the configured language. Import the UI only now, so module-level
    # labels are created in that language, and translate Qt's own buttons and menus to match.
    i18n.install_qt_translators(app)
    from noelle.app.ui.main_window import MainWindow

    window = MainWindow(ctx)
    window.show()
    if ctx.settings.get("runtime.autostart", False):
        ctx.runtime.start()
    ctx.hardware.start()
    window.start()
    from noelle.app.ui.setup_assistant import run_assistant, should_run

    if "--setup" in (argv or []) or should_run(ctx.settings):
        QTimer.singleShot(350, lambda: run_assistant(ctx, window))
    logging.getLogger("noelle").info("Noelle %s started", __version__)
    return app.exec()


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
