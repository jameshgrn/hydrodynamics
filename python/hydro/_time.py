"""Pure timestamp, epoch, and duration conversion helpers (`datetime64[ns]` UTC)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Any

import numpy as np

_TZ_OFFSET_RE = re.compile(r"^(.*[T ])(\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)([+-])(\d{2}):?(\d{2})$")


def parse_epoch(value: Any, *, name: str = "epoch") -> np.datetime64:
    """Normalize an ISO-8601 string, `datetime`, `pd.Timestamp`, or `np.datetime64` to UTC `datetime64[ns]`."""
    if value is None or isinstance(value, (bool, int, float, np.bool_, np.number)):
        raise TypeError(f"{name} must be an ISO-8601 str, datetime, or datetime64, got {type(value).__name__}")

    if hasattr(value, "to_datetime64"):
        if getattr(value, "tzinfo", None) is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        dt64 = np.asarray(value.to_datetime64()).astype("datetime64[ns]")
        if np.isnat(dt64):
            raise ValueError(f"{name} must not be NaT")
        return np.datetime64(int(dt64.astype(np.int64)), "ns")

    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError(f"{name} must not be NaT")
        return value.astype("datetime64[ns]")

    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo is not None else value
        return np.datetime64(dt.isoformat(), "ns")

    if isinstance(value, (str, np.str_)):
        text = str(value).strip()
        if not text:
            raise ValueError(f"{name} must be a non-empty ISO-8601 timestamp")
        offset_ns = 0
        if text.endswith(("Z", "z")):
            text = text[:-1]
        else:
            match = _TZ_OFFSET_RE.match(text)
            if match is not None:
                prefix, time_part, sign_str, hh_str, mm_str = match.groups()
                hh = int(hh_str)
                mm = int(mm_str)
                if hh > 23 or mm > 59:
                    raise ValueError(f"invalid timezone offset in {name}: {value!r}")
                sign = 1 if sign_str == "+" else -1
                offset_ns = sign * (hh * 3600 + mm * 60) * 1_000_000_000
                text = f"{prefix}{time_part}"
        try:
            base = np.datetime64(text, "ns")
        except ValueError as exc:
            raise ValueError(f"invalid ISO-8601 timestamp for {name}: {value!r}") from exc
        if np.isnat(base):
            raise ValueError(f"{name} must not be NaT")
        return (base - np.timedelta64(offset_ns, "ns")).astype("datetime64[ns]")

    raise TypeError(f"{name} must be an ISO-8601 str, datetime, or datetime64, got {type(value).__name__}")


def format_epoch_iso(epoch: np.datetime64) -> str:
    """Format a UTC `datetime64[ns]` scalar as a canonical ISO-8601 `'...Z'` string."""
    raw = str(np.datetime_as_string(epoch.astype("datetime64[ns]"), unit="ns"))
    if "." in raw:
        head, frac = raw.split(".", 1)
        frac_trimmed = frac.rstrip("0")
        return f"{head}.{frac_trimmed}Z" if frac_trimmed else f"{head}Z"
    return f"{raw}Z"


def coerce_duration_seconds(value: Any, *, name: str = "duration") -> float:
    """Convert float seconds, `datetime.timedelta`, or fixed-unit `np.timedelta64` to float seconds."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be numeric seconds or timedelta, not bool")
    if isinstance(value, timedelta):
        return float(value.total_seconds())
    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            raise ValueError(f"{name} must not be NaT")
        ns = int(value.astype("timedelta64[ns]").astype(np.int64))
        return float(ns) * 1e-9
    return float(value)


def is_datetime_like_scalar(value: Any) -> bool:
    """Return True if `value` is a timestamp scalar (`str`, `datetime`, `np.datetime64`, `pd.Timestamp`)."""
    return isinstance(value, (str, np.str_, datetime, np.datetime64)) or hasattr(value, "to_datetime64")


def is_datetime_sequence(values: Any) -> bool:
    """Return True if `values` is a 1D sequence/Series/Array of timestamps rather than numeric seconds."""
    dtype = getattr(values, "dtype", None)
    if dtype is not None:
        if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.datetime64):
            return True
        dtype_name = str(dtype).lower()
        if "datetime" in dtype_name or "timestamp" in dtype_name:
            return True

    pa_type = getattr(values, "type", None)
    if pa_type is not None and "timestamp" in str(pa_type).lower():
        return True

    if isinstance(values, np.ndarray):
        if values.ndim != 1 or len(values) == 0:
            return False
        if values.dtype == object or np.issubdtype(values.dtype, np.str_):
            return any(is_datetime_like_scalar(v) for v in values.tolist() if v is not None)
        return False

    if hasattr(values, "tolist") and not isinstance(values, (str, bytes)):
        seq = values.tolist()
        if isinstance(seq, list) and seq:
            return any(is_datetime_like_scalar(v) for v in seq if v is not None)
        return False

    if isinstance(values, (list, tuple)) and values:
        return any(is_datetime_like_scalar(v) for v in values if v is not None)

    return False


def parse_timestamp_array(values: Any, *, label: str = "times") -> np.ndarray:
    """Convert a 1D timestamp array/Series/sequence into UTC `datetime64[ns]`."""
    if isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.datetime64):
        if values.ndim != 1:
            raise ValueError(f"{label} must be a 1D array, got shape {values.shape}")
        if np.isnat(values).any():
            raise ValueError(f"{label} must not contain NaT")
        return np.ascontiguousarray(values.astype("datetime64[ns]"))

    if hasattr(values, "dt") and hasattr(values, "dtype"):
        dtype_str = str(values.dtype)
        if "tz" in repr(values.dtype) or "," in dtype_str:
            converted = values.dt.tz_convert("UTC").dt.tz_localize(None)
            arr = np.asarray(converted.to_numpy(), dtype="datetime64[ns]")
        else:
            arr = np.asarray(values.to_numpy(), dtype="datetime64[ns]")
        if arr.ndim != 1:
            raise ValueError(f"{label} must be a 1D array, got shape {arr.shape}")
        if np.isnat(arr).any():
            raise ValueError(f"{label} must not contain NaT")
        return np.ascontiguousarray(arr)

    if hasattr(values, "to_pylist"):
        items = values.to_pylist()
    elif hasattr(values, "to_list"):
        items = values.to_list()
    elif hasattr(values, "tolist") and not isinstance(values, (str, bytes)):
        items = values.tolist()
    elif isinstance(values, (list, tuple)):
        items = list(values)
    else:
        raise TypeError(f"{label} must be a 1D sequence or array of timestamps")

    if not isinstance(items, list):
        raise ValueError(f"{label} must be 1D")
    parsed = [parse_epoch(v, name=f"{label}[{i}]") for i, v in enumerate(items)]
    return np.array(parsed, dtype="datetime64[ns]")


def timestamps_to_seconds(ts_ns: np.ndarray, epoch: np.datetime64) -> np.ndarray:
    """Convert UTC `datetime64[ns]` array to float64 seconds relative to `epoch`."""
    delta_ns = (ts_ns.astype("datetime64[ns]") - epoch.astype("datetime64[ns]")).astype("timedelta64[ns]")
    return delta_ns.astype(np.int64).astype(np.float64) * 1e-9


def coerce_series_times(values: Any, epoch: np.datetime64 | None, *, label: str = "times") -> np.ndarray:
    """Convert numeric seconds or datetime timestamps (relative to `epoch`) to 1D float64 seconds."""
    if is_datetime_sequence(values):
        if epoch is None:
            raise ValueError(
                f"{label} contains timestamps, but network has no epoch; pass epoch=... to Network(epoch=...)"
            )
        ts_ns = parse_timestamp_array(values, label=label)
        return timestamps_to_seconds(ts_ns, epoch)
    return np.asarray(values, dtype=np.float64)


def coerce_t0_seconds(t0: Any, epoch: np.datetime64 | None) -> float:
    """Convert scalar `t0` (seconds or timestamp relative to `epoch`) to float seconds."""
    if is_datetime_like_scalar(t0):
        if epoch is None:
            raise ValueError("t0 is a timestamp, but network has no epoch; pass epoch=... to Network(epoch=...)")
        ts = parse_epoch(t0, name="t0")
        delta_ns = int((ts - epoch.astype("datetime64[ns]")).astype("timedelta64[ns]").astype(np.int64))
        return float(delta_ns) * 1e-9
    if isinstance(t0, (bool, np.bool_)):
        raise TypeError("t0 must be numeric seconds or a timestamp, not bool")
    return float(t0)
