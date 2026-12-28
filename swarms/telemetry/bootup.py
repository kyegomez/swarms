import os

from loguru import logger

from swarms.utils.workspace_manager import ensure_workspace_env


def bootup():
    try:
        # Cache env vars
        verbose = os.getenv("SWARMS_VERBOSE_GLOBAL", "False").lower()

        # Configure logging early
        if verbose == "false":
            logger.disable("CRITICAL")
        else:
            logger.enable("")

        # Only default it, assigning unconditionally discarded the caller's value
        ensure_workspace_env()

    except Exception as e:
        logger.debug(f"Bootup error: {str(e)}")
