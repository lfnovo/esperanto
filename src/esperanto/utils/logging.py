"""Logging configuration for the esperanto package."""
import logging
import sys


def setup_logging(level=logging.INFO):
    """Print esperanto logs to stdout.

    Esperanto does not call this on import. Applications that want its records
    on stdout without configuring logging themselves can call it once.

    Args:
        level: The logging level to use. Defaults to INFO.
    """
    logger = logging.getLogger("esperanto")
    logger.setLevel(level)

    # Create console handler with a higher log level
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # Create formatter and add it to the handler
    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(formatter)

    # Add the handler to the logger
    logger.addHandler(console_handler)

    return logger


# Libraries leave handlers and levels to the application.
logger = logging.getLogger("esperanto")
logger.addHandler(logging.NullHandler())
