from __future__ import annotations

import logging
import os
from typing import Optional


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    lvl = level or os.getenv("LOG_LEVEL", "INFO")
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(lvl.upper())
    handler = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s", "%Y-%m-%dT%H:%M:%S")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
