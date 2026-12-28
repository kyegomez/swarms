import math
from typing import Any, Optional


def finite_float(value: Any) -> Optional[float]:
    """Convert a value to a float when it is a finite number.

    Args:
        value: The value to convert, such as a number or numeric string.

    Returns:
        The float, or None when the value is not a number, NaN or an
        infinity.
    """
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return number if math.isfinite(number) else None
