"""Trusted exact scalar types shared by DIF validation boundaries."""

from __future__ import annotations

import numpy as np


_NUMPY_INTEGER_SCALAR_TYPES = (
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.intp,
    np.longlong,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.uintp,
    np.ulonglong,
)
_NUMPY_FLOATING_SCALAR_TYPES = (
    np.float16,
    np.float32,
    np.float64,
    np.longdouble,
)


def _exact_real(value: object, name: str) -> float:
    """Return a trusted real scalar without invoking caller conversion hooks."""
    value_type = type(value)
    if value_type is int or value_type is float:
        try:
            return float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be a real number") from exc
    if any(value_type is scalar_type for scalar_type in _NUMPY_INTEGER_SCALAR_TYPES):
        try:
            return float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be a real number") from exc
    if any(value_type is scalar_type for scalar_type in _NUMPY_FLOATING_SCALAR_TYPES):
        return float(value)
    raise ValueError(f"{name} must be a real number")
