"""Fatigue strength envelopes, and the DIN EN 13906 curves they are read from.

A Goodman line can be written as the upper stress a wire withstands for a given
lower stress of the cycle:

    upper_allowed(lower) = min(upper_at_zero + slope * lower, upper_max)

DIN EN 13906 prints its diagrams that way, and the modified Goodman line of
Shigley has the same form, so both methods share `FatigueEnvelope`.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import log10
from typing import Optional
import os

import numpy as np
import pandas as pd

from ..pymodels.material import get_material_dir

DEFAULT_WIRE_TYPE = "cold_drawn"  # for the materials added by the user


@dataclass(frozen=True)
class FatigueEnvelope:
    """Stresses in MPa."""
    upper_at_zero: float
    slope: float
    upper_max: float
    method: str
    source: str

    def allowed_upper(self, lower: float) -> float:
        return min(self.upper_at_zero + self.slope * lower, self.upper_max)

    def safety_factor(self, upper: float, lower: float) -> float:
        """Factor by which the whole cycle can grow before it reaches the
        envelope. Expects upper > 0 and |lower| <= upper."""
        return min(self.upper_at_zero / (upper - self.slope * lower), self.upper_max / upper)


@lru_cache(maxsize=None)
def _curves() -> pd.DataFrame:
    path = os.path.join(get_material_dir(), "DIN_fatigue_curves.csv")
    return pd.read_csv(path, dtype={"group": str})


@lru_cache(maxsize=None)
def _groups() -> pd.DataFrame:
    path = os.path.join(get_material_dir(), "DIN_fatigue_groups.csv")
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("material")


def get_wire_type(material_name: str) -> str:
    """'cold_drawn', 'oil_tempered' or 'austenitic'."""
    groups = _groups()
    return groups.at[material_name, "wire_type"] if material_name in groups.index else DEFAULT_WIRE_TYPE


def get_din_envelope(material_name: str, load: str, shot_peening: bool, wire_diameter: float,
                     number_cycles: float) -> tuple[Optional[FatigueEnvelope], bool]:
    """DIN EN 13906 envelope for a wire, with load 'shear' or 'bending'.

    Returns (envelope, covered). The envelope is None when DIN has no diagram
    for the case. `covered` is False when the wire is thicker, or the life
    longer, than the diagrams reach: the envelope is then the nearest curve,
    which is only an upper bound of the strength.

    Thinner wires use the thinnest curve and shorter lives the shortest one,
    as both are on the safe side.
    """
    groups, curves = _groups(), _curves()
    group = groups.at[material_name, "curve_group"] if material_name in groups.index else ""
    if not group:
        return None, False
    peened = "yes" if shot_peening else "no"
    rows = curves[(curves["group"] == group) & (curves["load"] == load) & (curves["peened"] == peened)]
    if rows.empty:
        return None, False

    def at_diameter(cycles):
        curve = rows[rows["cycles"] == cycles].sort_values("diameter")
        values = [np.interp(wire_diameter, curve["diameter"], curve[column])
                  for column in ("upper_at_zero", "knee_lower", "upper_max")]
        return np.array(values), curve["source"].iloc[0]

    lives = sorted(rows["cycles"].unique())
    longer = [life for life in lives if life >= number_cycles]
    shorter = [life for life in lives if life < number_cycles]
    if longer and shorter:
        (low, low_source), (high, high_source) = at_diameter(shorter[-1]), at_diameter(longer[0])
        weight = log10(number_cycles / shorter[-1]) / log10(longer[0] / shorter[-1])
        values = low + weight * (high - low)
        source = high_source if weight == 1 else f"{low_source} / {high_source}"
    else:
        values, source = at_diameter(longer[0] if longer else lives[-1])

    upper_at_zero, knee_lower, upper_max = (float(value) for value in values)
    envelope = FatigueEnvelope(upper_at_zero=upper_at_zero, slope=(upper_max - upper_at_zero) / knee_lower,
                               upper_max=upper_max, method="DIN EN 13906", source=source)
    return envelope, bool(longer) and wire_diameter <= rows["diameter"].max()
