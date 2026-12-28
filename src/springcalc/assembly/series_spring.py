"""Calculations for compression springs in series."""
import numpy as np
from pint import Quantity
from .spring_assembly import SpringAssembly


class SeriesSprings(SpringAssembly):
    """Compression springs in series: every member carries the same force
    and their deflections add up."""

    @property
    def spring_constant(self) -> Quantity:
        """Equivalent constant while every spring is working and none is solid."""
        return 1 / sum(1 / s.spring_constant for s in self.springs)

    @property
    def free_length(self) -> Quantity:
        return sum(s.free_length for s in self.springs)

    @property
    def solid_length(self) -> Quantity:
        return sum(s.solid_length for s in self.springs)

    @classmethod
    def _combine_curves(cls, curves) -> tuple[np.ndarray, np.ndarray]:
        # Same force in every member: add their lengths at each point
        forces = np.unique(np.concatenate([curve[0] for curve in curves]))
        return forces, sum(cls._length_at(curve, forces) for curve in curves)

    @classmethod
    def _split_length(cls, curves, length) -> list[float]:
        force = cls._force_at(cls._combine_curves(curves), length)
        return [cls._length_at(curve, force) for curve in curves]
