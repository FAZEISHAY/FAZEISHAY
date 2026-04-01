from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0:
        return default
    return numerator / denominator


def mean(values: Iterable[float], default: float = 0.0) -> float:
    sequence = list(values)
    if not sequence:
        return default
    return sum(sequence) / len(sequence)


def variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return sum((value - avg) ** 2 for value in values) / (len(values) - 1)


def stdev(values: Sequence[float]) -> float:
    return math.sqrt(variance(values))


def slope(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    x_mean = (len(values) - 1) / 2
    y_mean = mean(values)
    numerator = 0.0
    denominator = 0.0
    for index, value in enumerate(values):
        x_delta = index - x_mean
        y_delta = value - y_mean
        numerator += x_delta * y_delta
        denominator += x_delta * x_delta
    return safe_div(numerator, denominator)


def normalized_change(current: float, baseline: float) -> float:
    return safe_div(current - baseline, abs(baseline), 0.0)


def bounded_sigmoid(value: float) -> float:
    return clamp(1.0 / (1.0 + math.exp(-value)))


def latest(values: Sequence[float], default: float = 0.0) -> float:
    if not values:
        return default
    return values[-1]


def confidence_from_components(*values: float) -> float:
    filtered = [clamp(value) for value in values if value is not None]
    if not filtered:
        return 0.0
    return clamp(mean(filtered))


def hash_to_unit(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    integer = int(digest[:12], 16)
    return integer / float(16**12 - 1)


def percentile_rank(value: float, population: Sequence[float]) -> float:
    if not population:
        return 0.0
    count = sum(1 for item in population if item <= value)
    return clamp(count / len(population))


def sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0
