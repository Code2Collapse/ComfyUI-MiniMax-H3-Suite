"""A typed frame rate as an exact fraction (L9.125, L9.447)."""
from __future__ import annotations

from fractions import Fraction

NTSC = (24, 30, 48, 60, 120)


def exact_fps(fps, max_denominator: int = 1_000_000) -> Fraction:
    """23.976 / 29.97 / 47.952 / 59.94 / 119.88 are the x/1001 rates a plate reports, not 2997/125; any other rate is
    the closest fraction, as before."""
    x = float(fps)
    for n in NTSC:
        if abs(x - n * 1000 / 1001) < 5e-4:
            return Fraction(n * 1000, 1001)
    return Fraction(x).limit_denominator(max_denominator)
