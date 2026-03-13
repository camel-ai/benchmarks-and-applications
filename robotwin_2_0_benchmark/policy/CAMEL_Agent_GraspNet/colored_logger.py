# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
"""Colorized console logging utilities shared by RoboTwin policies."""

import logging
import os
from typing import Any

from termcolor import colored

# Force termcolor to always output colors, even when piped
os.environ["FORCE_COLOR"] = "1"

import termcolor

termcolor._can_do_colour = lambda stream: True  # type: ignore[attr-defined]

# Define a custom log level `OK` (between INFO and WARNING)
OK_LEVEL = 25
logging.addLevelName(OK_LEVEL, "OK")


def ok(self: logging.Logger, message: str, *args: Any, **kwargs: Any) -> None:
    if self.isEnabledFor(OK_LEVEL):
        self._log(OK_LEVEL, message, args, **kwargs, stacklevel=2)


logging.Logger.ok = ok  # type: ignore[attr-defined]


class ConsoleFormatter(logging.Formatter):
    """Colorized log formatter for console output."""

    MESSAGE_STR = "%(message)s (%(filename)s:%(lineno)d)"

    LEVEL_COLORS = {
        logging.DEBUG: {"color": "magenta", "attrs": ["bold"]},
        logging.INFO: {"color": "blue", "attrs": ["bold"]},
        OK_LEVEL: {"color": "green", "attrs": ["bold"]},
        logging.WARNING: {"color": "yellow", "attrs": ["bold"]},
        logging.ERROR: {"color": "red", "attrs": ["bold"]},
        logging.CRITICAL: {"color": "white", "attrs": ["bold"], "bg": "on_red"},
    }

    LEVEL_FORMATS = {
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO",
        OK_LEVEL: "OK",
        logging.WARNING: "WARNING",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "CRITICAL",
    }

    def __init__(self, module_name: str = "") -> None:
        super().__init__()
        self.module_name = module_name

    def _format_module_label(self, record: logging.LogRecord) -> str:
        if self.module_name:
            return self.module_name
        record_name = getattr(record, "name", "")
        if not record_name:
            return ""
        parts = record_name.split(".")
        if len(parts) == 1:
            return parts[0]
        return f"{parts[0]}:{parts[-1]}"

    def format(self, record: logging.LogRecord) -> str:
        level_color_info = self.LEVEL_COLORS.get(
            record.levelno, {"color": "white", "attrs": []}
        )
        level_color = level_color_info["color"]
        level_attrs = level_color_info["attrs"]
        bg_color = level_color_info.get("bg", None)
        level_name = self.LEVEL_FORMATS.get(record.levelno, record.levelname)
        module_label = self._format_module_label(record)
        module_part = ""
        if module_label:
            module_part = colored(f"[{module_label}]", "cyan", attrs=["bold"])
        if bg_color:
            level_part = colored(
                f"[{level_name}]", level_color, bg_color, attrs=level_attrs
            )
        else:
            level_part = colored(f"[{level_name}]", level_color, attrs=level_attrs)
        head_fmt = f"{module_part} {level_part} " if module_part else f"{level_part} "
        color_map = {
            logging.DEBUG: "magenta",
            logging.INFO: "white",
            OK_LEVEL: "green",
            logging.WARNING: "yellow",
            logging.ERROR: "red",
            logging.CRITICAL: "white",
        }
        msg_fmt = colored(self.MESSAGE_STR, color_map.get(record.levelno, level_color))
        date_fmt = colored("%(asctime)s", "white", attrs=["dark"])
        separator = colored(" - ", "white", attrs=["dark"])
        full_fmt = f"{date_fmt}{separator}{head_fmt}{msg_fmt}"
        formatter = logging.Formatter(full_fmt)
        return formatter.format(record)


class CustomLogger:
    def __init__(
        self, logger_name="CAMEL-Agent", console_logging_level="INFO", module_name=""
    ):
        self.logger_name = logger_name
        env_log_level = os.environ.get("LOG_LEVEL", "").upper()
        if env_log_level in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            console_logging_level = env_log_level
        logger = logging.getLogger(self.logger_name)
        logger.handlers.clear()
        logger.propagate = False
        if console_logging_level is not None:
            ch = logging.StreamHandler()
            ch.setLevel(console_logging_level)
            ch.setFormatter(ConsoleFormatter(module_name=module_name))
            logger.addHandler(ch)
            logger.setLevel(console_logging_level)

    def get_logger(self):
        return logging.getLogger(self.logger_name)


def get_logger(module_name: str = "") -> logging.Logger:
    """Return a named logger with colorized console output."""
    return CustomLogger(module_name=module_name).get_logger()


CAMEL_AGENT_DEFAULT_LOGGER = CustomLogger().get_logger()
