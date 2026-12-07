"""Persistent application logs with bounded disk use. Transcript contents are not logged."""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app_paths import get_user_data_root

LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3


def configure_logging(project_root: Path) -> None:
    log_dir = get_user_data_root(project_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(getattr(h, "_spiker_file", False) for h in root.handlers):
        errors = RotatingFileHandler(log_dir / "errors.log", maxBytes=LOG_MAX_BYTES,
                                     backupCount=LOG_BACKUP_COUNT, encoding="utf-8")
        errors.setLevel(logging.ERROR)
        errors.setFormatter(fmt)
        errors._spiker_file = True
        root.addHandler(errors)
        app = RotatingFileHandler(log_dir / "application.log", maxBytes=LOG_MAX_BYTES,
                                  backupCount=LOG_BACKUP_COUNT, encoding="utf-8")
        app.setLevel(logging.INFO)
        app.setFormatter(fmt)
        app._spiker_file = True
        root.addHandler(app)
        processing = RotatingFileHandler(log_dir / "processing.log", maxBytes=LOG_MAX_BYTES,
                                         backupCount=LOG_BACKUP_COUNT, encoding="utf-8")
        processing.setLevel(logging.INFO)
        processing.setFormatter(fmt)
        processing._spiker_file = True
        process_logger = logging.getLogger("processing")
        process_logger.addHandler(processing)
        process_logger.setLevel(logging.INFO)
        process_logger.propagate = False
    logging.getLogger(__name__).info("Logging initialized")
