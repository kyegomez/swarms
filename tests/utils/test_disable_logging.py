import warnings

from swarms.utils.disable_logging import disable_logging


def test_disable_logging_leaves_user_warnings_visible():
    """UserWarnings belong to the application and its other libraries."""
    with warnings.catch_warnings():
        warnings.resetwarnings()

        disable_logging()

        ignored = [
            f
            for f in warnings.filters
            if f[0] == "ignore" and issubclass(UserWarning, f[2])
        ]
        assert ignored == []
