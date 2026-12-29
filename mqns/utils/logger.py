import os
import sys
from logging import DEBUG, ERROR, INFO, WARNING, Logger, LoggerAdapter, StreamHandler, getLogger
from typing import Any, Literal, Protocol, cast, override

from mqns.utils.types import unwrap_cast
from mqns.utils.visualizer import QnetVisualizerMixin


class SimulatorLike(Protocol):
    _pool: Any
    accuracy: int
    tc: Any


class CustomAdapter(LoggerAdapter, QnetVisualizerMixin):
    _simulator: SimulatorLike | None = None

    @property
    def _now(self) -> float:
        """
        Retrieve current timestamp in seconds.

        Pre-conditions:

        * ``self._simulator`` must exist.
        """
        simulator = unwrap_cast(self._simulator)
        return simulator._pool.tc / simulator.accuracy

    @override
    def process(self, msg, kwargs):
        if self._simulator:
            msg = f"[{self._now}] {msg}"
        return msg, kwargs

    def install(self, simulator: SimulatorLike | None) -> None:
        """
        Prepend simulator timestamp to log entries.
        """
        self._simulator = simulator

    def set_default_level(self, dflt_level: Literal["CRITICAL", "FATAL", "ERROR", "WARN", "INFO", "DEBUG"]) -> None:
        """
        Configure logging level.

        If ``MQNS_LOGLVL`` environment variable contains a valid log level, it is used.
        Otherwise, ``dflt_level`` is used as the logging level.
        """
        try:
            env_level = os.getenv("MQNS_LOGLVL", dflt_level)
            self.setLevel(env_level)
        except ValueError:  # MQNS_LOGLVL is not a valid level
            self.setLevel(dflt_level)


log = CustomAdapter(getLogger("mqns"))
"""
The default logger used by MQNS.
"""

log.set_default_level("INFO")
cast(Logger, log.logger).addHandler(StreamHandler(sys.stdout))


class LogSelfMixin:
    """
    Mixin class for prepending ``self`` onto each log message.
    """

    __slots__ = ()

    def log_debug(self, msg: str, *args: Any) -> None:
        if log.isEnabledFor(DEBUG):
            log.debug("%s: " + msg, self, *args)

    def log_info(self, msg: str, *args: Any) -> None:
        if log.isEnabledFor(INFO):
            log.info("%s: " + msg, self, *args)

    def log_warning(self, msg: str, *args: Any) -> None:
        if log.isEnabledFor(WARNING):
            log.warning("%s: " + msg, self, *args)

    def log_error(self, msg: str, *args: Any) -> None:
        if log.isEnabledFor(ERROR):
            log.error("%s: " + msg, self, *args)
