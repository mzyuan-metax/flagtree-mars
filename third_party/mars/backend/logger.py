import logging
from logging.handlers import RotatingFileHandler
import os
import sys


class TritonLogger:
    """
    A Python logger class that encapsulates the standard logging module,
    mimicking some functionalities of spdlog. Now supports setting log level via environment variable HCTRITON_LOG_LEVEL.
    Possible values for HCTRITON_LOG_LEVEL: TRACE, DEBUG, INFO, WARNING, ERROR, CRITICAL (case-insensitive).
    If set, it overrides the 'level' parameter in __init__.
    """

    LEVEL_TRACE = logging.DEBUG - 5  # Custom trace level

    # Mapping from string to logging levels
    LEVEL_MAP = {
        "TRACE": LEVEL_TRACE,
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,  # Alias for WARNING
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }

    def __init__(
        self,
        name: str = "hcTriton_logger",
        level: int = logging.ERROR,  # Default level, can be overridden by env var
        console: bool = True,
        filename: str = None,
        max_file_size: int = 5 * 1024 * 1024,  # 5 MB
        backup_count: int = 5,
        async_mode: bool = False,
        log_format: str = "[%(asctime)s] [%(filename)s:%(lineno)d] [%(process)d] [%(name)s] [%(levelname)s] %(message)s",
        date_format: str = "%Y-%m-%d %H:%M:%S",
    ):
        logging.addLevelName(self.LEVEL_TRACE, "TRACE")

        # Check for environment variable HCTRITON_LOG_LEVEL
        env_level = os.getenv("HCTRITON_LOG_LEVEL")
        if env_level:
            env_level_upper = env_level.upper()
            if env_level_upper in self.LEVEL_MAP:
                level = self.LEVEL_MAP[env_level_upper]
            else:
                # Fallback to default if invalid, and log a warning
                self.logger = logging.getLogger(name)  # Temporary logger for warning
                self.logger.warning(f"Invalid HCTRITON_LOG_LEVEL '{env_level}', using default level.")

        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        formatter = logging.Formatter(log_format, datefmt=date_format)

        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

        if filename:
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            file_handler = RotatingFileHandler(
                filename,
                maxBytes=max_file_size,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

        # Async mode placeholder (if needed)

    def set_level(self, level: int):
        """Set the logging level."""
        self.logger.setLevel(level)

    def trace(self, msg: str, *args, **kwargs):
        """Log at TRACE level."""
        self.logger.log(self.LEVEL_TRACE, msg, *args, **kwargs)

    def debug(self, msg: str, *args, **kwargs):
        """Log at DEBUG level."""
        self.logger.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args, **kwargs):
        """Log at INFO level."""
        self.logger.info(msg, *args, **kwargs)

    def warn(self, msg: str, *args, **kwargs):
        """Log at WARNING level (alias for warn in spdlog)."""
        self.logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs):
        """Log at ERROR level."""
        self.logger.error(msg, *args, **kwargs)

    def critical(self, msg: str, *args, **kwargs):
        """Log at CRITICAL level."""
        self.logger.critical(msg, *args, **kwargs)

    def flush(self):
        """Flush all handlers (similar to spdlog's flush)."""
        for handler in self.logger.handlers:
            handler.flush()


hctriton_logger = TritonLogger()


def metadata_get(metadata, key, default=None):
    if metadata is None:
        return default
    get = getattr(metadata, "get", None)
    if get is not None:
        try:
            return get(key, default)
        except TypeError:
            pass
    value = getattr(metadata, key, default)
    if value is not default:
        return value
    try:
        return metadata[key]
    except (KeyError, TypeError):
        return default
