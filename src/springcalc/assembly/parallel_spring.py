"""Calculations for compression springs in parallel."""
import numpy as np
from pint import Quantity
from .spring_assembly import SpringAssembly
from ..pymodels.units import ureg


class ParallelSprings(SpringAssembly):
    """Compression springs in parallel, all resting on the same base: their
    forces add up. With different free lengths, the longest member starts
    working first and the others join as the plate reaches them."""

    @property
    def spring_constant(self) -> Quantity:
        """Equivalent constant while every spring is working and none is solid."""
        return sum(s.spring_constant for s in self.springs)

    @property
    def free_length(self) -> Quantity:
        return max(s.free_length for s in self.springs)

    @property
    def solid_length(self) -> Quantity:
        """The first member to become solid stops the whole assembly."""
        return max(s.solid_length for s in self.springs)

    @classmethod
    def _combine_curves(cls, curves) -> tuple[np.ndarray, np.ndarray]:
        # Same length in every member: add their forces at each point
        lengths = np.unique(np.concatenate([curve[1] for curve in curves]))[::-1]
        lengths = lengths[lengths >= max(curve[1][-1] for curve in curves)]
        return sum(cls._force_at(curve, lengths) for curve in curves), lengths

    @classmethod
    def _split_length(cls, curves, length) -> list[float]:
        # A member the plate has not reached yet keeps its free length
        return [min(curve[1][0], length) for curve in curves]

    def spring_forces(self, current_length) -> list[Quantity]:
        """Return the force carried by each member at a given length."""
        length = self._validate_length(current_length).magnitude
        return [float(self._force_at(self._member_curve(s), length)) * ureg.N
                for s in self.springs]
