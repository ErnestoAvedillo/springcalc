"""Calculations for compression springs pushing against each other."""
from typing import Optional, Union
import numpy as np
from pint import Quantity
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from .spring_assembly import LENGTH_TOLERANCE, SpringAssembly
from ..lineal.compresion import CompressionSpring as CS
from ..lineal.generic_compression import CompressionSpringGeneral as CSG
from ..pymodels.units import ureg


class OpposingSprings(BaseModel):
    """A part held between two compression springs, inside a fixed space:

        |--- left --->[part]<--- right ---|
        |<--------- total_length -------->|

    The position of the part is the distance from the left wall to the part,
    that is, the space left for the left spring. Forces on the part are
    positive towards the right. Plain numbers are taken as mm and N.

    Each side can be a spring (also a CompressionSpringGeneral) or another
    assembly."""
    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)
    left: Union[CS, CSG, SpringAssembly]
    right: Union[CS, CSG, SpringAssembly]
    total_length: Quantity
    part_thickness: Quantity = 0.0 * ureg.mm
    required_safety_factor: Optional[float] = Field(default=None, gt=0)  # design requirement, see SpringAssembly

    @field_validator('total_length', 'part_thickness', mode='before')
    @classmethod
    def validate_dimensions(cls, value):
        if isinstance(value, (int, float)):
            value = value * ureg.mm
        elif isinstance(value, str):
            value = ureg(value)
        if not isinstance(value, Quantity) or not value.check('[length]'):
            raise ValueError(f"Invalid length: {value}")
        if value.magnitude < 0:
            raise ValueError("Lengths cannot be negative.")
        return value.to('mm')

    @model_validator(mode='after')
    def validate_fit(self):
        for spring in (self.left, self.right):
            SpringAssembly._check_spring(spring)
        self._check_fit()
        return self

    def _check_fit(self):
        tolerance = LENGTH_TOLERANCE * ureg.mm
        if self.available_length < self.left.solid_length + self.right.solid_length - tolerance:
            raise ValueError("The springs do not fit in the total length, even when solid.")
        if self.available_length > self.left.free_length + self.right.free_length + tolerance:
            raise ValueError("The springs are loose: the total length is greater than their free lengths.")

    @property
    def available_length(self) -> Quantity:
        """Space shared by both springs."""
        return self.total_length - self.part_thickness

    @property
    def spring_constant(self) -> Quantity:
        """Equivalent constant while every spring is working. The forces are
        subtracted, but the constants add up."""
        return self.left.spring_constant + self.right.spring_constant

    @property
    def position_range(self) -> tuple[Quantity, Quantity]:
        """Positions where the left and the right spring become solid."""
        return self.left.solid_length, self.available_length - self.right.solid_length

    def _forces_at(self, positions):
        """Forces (N) of the left and right springs at some positions (mm)."""
        available = self.available_length.magnitude
        return (SpringAssembly._force_at(SpringAssembly._member_curve(self.left), positions),
                SpringAssembly._force_at(SpringAssembly._member_curve(self.right), available - positions))

    def _net_force_curve(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the positions (mm, ascending) and net forces (N, descending)
        of the points where the slope changes."""
        self._check_fit()  # a nested assembly may have changed
        return self._combine_curves(SpringAssembly._member_curve(self.left),
                                    SpringAssembly._member_curve(self.right),
                                    self.available_length.magnitude)

    @staticmethod
    def _combine_curves(left, right, available) -> tuple[np.ndarray, np.ndarray]:
        """Net force curve from the load curves of both sides."""
        left_lengths, right_lengths = left[1], right[1]
        positions = np.concatenate([left_lengths, available - right_lengths])
        positions = np.unique(np.clip(positions, left_lengths[-1], available - right_lengths[-1]))
        return positions, (SpringAssembly._force_at(left, positions)
                           - SpringAssembly._force_at(right, available - positions))

    def _validate_position(self, position) -> float:
        self._check_fit()
        position = position * ureg.mm if isinstance(position, (int, float)) else position.to('mm')
        start, end = self.position_range
        tolerance = LENGTH_TOLERANCE * ureg.mm
        if not start - tolerance <= position <= end + tolerance:
            raise ValueError(f"The position must be between {start:.2f~P} and {end:.2f~P}.")
        return position.magnitude

    def spring_lengths(self, position) -> tuple[Quantity, Quantity]:
        """Return the length of the left and right springs. A spring that has
        lost contact with the part keeps its free length."""
        position = self._validate_position(position) * ureg.mm
        return (min(position, self.left.free_length),
                min(self.available_length - position, self.right.free_length))

    def spring_forces(self, position) -> tuple[Quantity, Quantity]:
        """Return the force of the left and right springs, both positive."""
        left, right = self._forces_at(self._validate_position(position))
        return float(left) * ureg.N, float(right) * ureg.N

    def _spring_loads(self, position, spring_curve=None) -> list:
        """(spring, force in N) of every single spring, left side first."""
        return (SpringAssembly._spring_loads(self.left, position, spring_curve)
                + SpringAssembly._spring_loads(self.right, self.available_length.magnitude - position, spring_curve))

    def safety_factors(self, position1, position2) -> list[float]:
        """Return the fatigue safety factor of every single spring, left side
        first, when the part moves between two positions."""
        loads1, loads2 = (self._spring_loads(self._validate_position(p)) for p in (position1, position2))
        return [SpringAssembly._safety_factor(spring, force1, force2)
                for (spring, force1), (_, force2) in zip(loads1, loads2)]

    def net_force(self, position) -> Quantity:
        """Return the force of both springs on the part."""
        left, right = self.spring_forces(position)
        return left - right

    def position_at_force(self, external_force) -> Quantity:
        """Return where the part rests under an external force. If the force
        is too high, the part stays where the spring becomes solid."""
        if isinstance(external_force, (int, float)):
            external_force = external_force * ureg.N
        positions, net_forces = self._net_force_curve()
        # At rest, net force + external force = 0. interp needs ascending x
        return float(np.interp(-external_force.to('N').magnitude,
                               net_forces[::-1], positions[::-1])) * ureg.mm

    @property
    def equilibrium_position(self) -> Quantity:
        """Position where the part rests without external force."""
        return self.position_at_force(0)

    @property
    def equilibrium_force(self) -> Quantity:
        """Force of each spring at the equilibrium position (preload)."""
        return self.spring_forces(self.equilibrium_position)[0]
