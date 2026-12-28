import os
import sys
from contextlib import suppress

from loguru import logger

# The stderr handler loguru adds when it is imported.
_LOGURU_HANDLER_ID = 0

# Log directory and SWARMS_LOG_FILES value the current handlers were built for.
_CONFIGURED_DIR = None
_FILE_HANDLER_IDS = []

# Ceiling for a single per-module log file before it is rolled to ".1".
MODULE_LOG_MAX_BYTES = 10 * 1024 * 1024

LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)


def get_log_dir() -> str:
    """
    Directory every log file is written to: {WORKSPACE_DIR}/logs.

    Falls back to agent_workspace when WORKSPACE_DIR is unset, matching
    the default used elsewhere in the package.

    Returns:
        str: Path to the log directory.
    """
    workspace = os.getenv("WORKSPACE_DIR") or "agent_workspace"
    return os.path.join(workspace, "logs")


def log_files_enabled() -> bool:
    """
    Whether log files should be written, read from SWARMS_LOG_FILES.

    Returns:
        bool: True when SWARMS_LOG_FILES is True; False by default.
    """
    value = os.getenv("SWARMS_LOG_FILES", "False")
    return value.strip().lower() in ("true", "1", "yes", "on")


def global_logger_enabled() -> bool:
    """
    Whether Swarms may log at all, read from SWARMS_GLOBAL_LOGGER_ON.

    Returns:
        bool: False when SWARMS_GLOBAL_LOGGER_ON is False; True by default.
    """
    value = os.getenv("SWARMS_GLOBAL_LOGGER_ON", "True")
    return value.strip().lower() in ("true", "1", "yes", "on")


def apply_global_logger_switch() -> bool:
    """
    Silence every Swarms module when the global logger is switched off.

    Returns:
        bool: True when Swarms logging is on.
    """
    enabled = global_logger_enabled()
    if not enabled:
        # By package name, so modules that import loguru directly are covered.
        logger.disable("swarms")

    return enabled


def _module_log_router(message) -> None:
    """
    Append each record to a file named after the module that emitted it.

    {workspace}/logs/graph_workflow.log then holds that module's lines and
    nothing else, so one component can be read in isolation while the combined
    log still shows the whole call chain interleaved.

    Routing on record["name"] rather than registering a handler per caller
    of initialize_logger is what makes this complete: most modules import
    logger from loguru directly and never call it, so a per-caller
    scheme would silently miss them — agent and conversation included.

    Files are opened on demand, so only modules that actually log get one.

    Args:
        message: The loguru message; message.record carries the metadata.
    """
    name = message.record["name"] or ""
    if not name.startswith("swarms"):
        return

    path = os.path.join(
        get_log_dir(), f"{name.rsplit('.', 1)[-1]}.log"
    )
    try:
        # Size only: the combined log gets loguru's time-based rotation, this just caps a chatty module.
        if os.path.getsize(path) > MODULE_LOG_MAX_BYTES:
            os.replace(path, f"{path}.1")
    except OSError:
        pass

    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(message)
    except OSError:
        # Logging must never take down the caller.
        pass


def initialize_logger(log_folder: str = "swarms"):
    """
    Return the shared logger, configuring its handlers on first call.

    Handlers the application added are kept, and no console handler is
    added when the application removed loguru's default one.

    Args:
        log_folder (str): Unused, kept for backwards compatibility.

    Returns:
        logger: The logger instance.
    """
    global _CONFIGURED_DIR

    if not apply_global_logger_switch():
        return logger

    log_dir = get_log_dir()
    write_files = log_files_enabled()
    if (log_dir, write_files) == _CONFIGURED_DIR:
        return logger

    if _CONFIGURED_DIR is None:
        # diagnose prints traceback locals, which can hold keys, so only a verbose console gets it.
        verbose = os.getenv("SWARMS_VERBOSE_GLOBAL", "False").lower()
        # Raises, skipping the console, if the application removed it first.
        with suppress(ValueError):
            logger.remove(_LOGURU_HANDLER_ID)
            logger.add(
                sys.stdout,
                colorize=True,
                format=LOG_FORMAT,
                level="INFO",
                backtrace=True,
                diagnose=verbose == "true",
            )
    _CONFIGURED_DIR = (log_dir, write_files)

    while _FILE_HANDLER_IDS:
        with suppress(ValueError):
            logger.remove(_FILE_HANDLER_IDS.pop())

    if write_files:
        try:
            os.makedirs(log_dir, exist_ok=True)
        except OSError as e:
            # WORKSPACE_DIR may be unwritable, and failing to write logs must never stop `import swarms`.
            logger.warning(
                f"Log directory {log_dir!r} is unavailable "
                f"({e}); logging to the console only."
            )
            return logger

        # Add file logging (rotating)
        log_file_path = os.path.join(
            log_dir, "swarms_{time:YYYY-MM-DD}.log"
        )
        combined_id = logger.add(
            log_file_path,
            rotation="1 day",
            retention="10 days",
            level="INFO",
            backtrace=True,
            diagnose=False,
            enqueue=True,
            format=LOG_FORMAT,
        )

        # Per-module files, routed by the emitting module, not the caller.
        router_id = logger.add(
            _module_log_router,
            level="INFO",
            diagnose=False,
            format=LOG_FORMAT,
        )
        _FILE_HANDLER_IDS.extend([combined_id, router_id])

    return logger


apply_global_logger_switch()
