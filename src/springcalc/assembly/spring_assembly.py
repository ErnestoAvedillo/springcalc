"""Common base for groups of compression springs working together."""
from abc import ABC, abstractmethod
from typing import Optional, Union
import numpy as np
from pint import Quantity
from pydantic import BaseModel, Field, model_validator
from ..lineal.compresion import CompressionSpring as CS
from ..lineal.generic_compression import CompressionSpringGeneral as CSG
from ..lineal.goodman import GoodmanAnalyzer, GoodmanData
from ..pymodels.units import ureg

LENGTH_TOLERANCE = 1e-6  # mm, absorbs floating point noise at the curve ends

SingleSpring = Union[CS, CSG]


class SpringAssembly(BaseModel, ABC):
    """Group of compression springs. Each member can be a spring or another
    assembly. Plain numbers are taken as mm and N.

    Every member is described by its load curve, made of straight segments. A
    CompressionSpring needs only one, from free to solid; the curve of a
    CompressionSpringGeneral is the simulated one, which gets stiffer as its
    coils touch. An assembly only combines the curves of its members, so they
    can be nested freely.

    `required_safety_factor` is a design requirement for every spring, used
    when the assembly is fitted to a curve. `safety_factors` calculates the
    real ones."""
    springs: list[Union[CS, CSG, "SpringAssembly"]] = Field(min_length=1)
    required_safety_factor: Optional[float] = Field(default=None, gt=0)

    @staticmethod
    def _check_spring(spring):
        if isinstance(spring, SpringAssembly):
            return  # its own springs were checked when they were added
        if not isinstance(spring, SingleSpring):
            raise ValueError("Every spring must be a CompressionSpring, a CompressionSpringGeneral or an assembly.")
        if spring.spring_constant.magnitude <= 0 or spring.solid_length.magnitude <= 0:
            hint = " Call calculate_spring_properties() after set_geometry()." if isinstance(spring, CSG) else ""
            raise ValueError("Every spring must have its geometry defined." + hint)

    @model_validator(mode='after')
    def validate_springs(self):
        for spring in self.springs:
            self._check_spring(spring)
        return self

    def _contains(self, assembly) -> bool:
        """Tell whether an assembly is this one or is nested inside it."""
        return self is assembly or any(
            s._contains(assembly) for s in self.springs if isinstance(s, SpringAssembly))

    def add(self, spring: Union[CS, CSG, "SpringAssembly"]) -> None:
        """Add a spring or another assembly."""
        # list.append does not trigger pydantic validation
        self._check_spring(spring)
        if isinstance(spring, SpringAssembly) and spring._contains(self):
            raise ValueError("An assembly cannot contain itself.")
        self.springs.append(spring)

    def remove(self, spring: Union[CS, CSG, "SpringAssembly"]) -> None:
        """Remove a direct member. Pass the same object that was added."""
        # list.remove compares values, so it could take out an identical spring
        for i, member in enumerate(self.springs):
            if member is spring:
                break
        else:
            raise ValueError("The spring is not a direct member of this assembly.")
        if len(self.springs) == 1:
            raise ValueError("The last spring of an assembly cannot be removed.")
        del self.springs[i]

    @property
    @abstractmethod
    def spring_constant(self) -> Quantity:
        """Equivalent constant while every spring is working. For a
        CompressionSpringGeneral, the one it has before its coils touch."""

    @property
    @abstractmethod
    def free_length(self) -> Quantity:
        """Length of the assembly without load."""

    @property
    @abstractmethod
    def solid_length(self) -> Quantity:
        """Minimum length of the assembly."""

    @classmethod
    @abstractmethod
    def _combine_curves(cls, curves) -> tuple[np.ndarray, np.ndarray]:
        """Combine the load curves of the members into the assembly's."""

    def _load_curve(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the forces (N, ascending) and lengths (mm, descending) of
        the points of the load curve, from free to solid."""
        return self._member_curve(self)

    @staticmethod
    def _member_curve(spring, spring_curve=None) -> tuple[np.ndarray, np.ndarray]:
        """Load curve of a member, either a spring or an assembly.
        `spring_curve` can replace the curve of the single springs."""
        if isinstance(spring, SpringAssembly):
            return spring._combine_curves([spring._member_curve(s, spring_curve) for s in spring.springs])
        if spring_curve is not None:
            return spring_curve(spring)
        if isinstance(spring, CSG):
            return SpringAssembly._simulated_curve(spring)
        free = spring.free_length.to('mm').magnitude
        solid = spring.solid_length.to('mm').magnitude
        constant = spring.spring_constant.to('N/mm').magnitude
        return np.array([0.0, constant * (free - solid)]), np.array([free, solid])

    @staticmethod
    def _simulated_curve(spring: CSG) -> tuple[np.ndarray, np.ndarray]:
        """Load curve of a variable-geometry spring, cut at its solid length."""
        free = spring.free_length.to('mm').magnitude
        solid = spring.solid_length.to('mm').magnitude
        travel, forces = spring._get_load_curve()  # it already includes the preload
        inside = travel < free - solid
        lengths = np.append(free - travel[inside], solid)
        forces = np.append(forces[inside], np.interp(free - solid, travel, forces))
        if forces[0] > 0:
            # A preloaded spring does not move until the force exceeds its
            # preload, and gives no force to a plate that does not reach it
            lengths[0] = free - LENGTH_TOLERANCE
            forces, lengths = np.insert(forces, 0, 0.0), np.insert(lengths, 0, free)
        return forces, lengths

    @staticmethod
    def _length_at(curve, force):
        """Length at a force. Beyond the solid force it stays solid."""
        forces, lengths = curve
        return np.interp(force, forces, lengths)

    @staticmethod
    def _force_at(curve, length):
        """Force at a length. Above the free length there is no force."""
        forces, lengths = curve
        return np.interp(length, lengths[::-1], forces[::-1])  # interp needs ascending x

    @classmethod
    @abstractmethod
    def _split_length(cls, curves, length) -> list[float]:
        """Length (mm) of each member, from their curves and the total length."""

    def _member_lengths(self, length) -> list[Quantity]:
        curves = [self._member_curve(s) for s in self.springs]
        return [float(value) * ureg.mm for value in self._split_length(curves, length)]

    @staticmethod
    def _spring_loads(member, length, spring_curve=None) -> list:
        """Return (spring, force in N) for every single spring of a member,
        however nested, when the member is compressed to a length (mm)."""
        if not isinstance(member, SpringAssembly):
            curve = SpringAssembly._member_curve(member, spring_curve)
            return [(member, float(SpringAssembly._force_at(curve, length)))]
        curves = [member._member_curve(s, spring_curve) for s in member.springs]
        return [load for s, s_length in zip(member.springs, member._split_length(curves, length))
                for load in SpringAssembly._spring_loads(s, s_length, spring_curve)]

    @staticmethod
    def _safety_factor(spring, force1, force2) -> float:
        """Fatigue safety factor of a spring working between two forces (N)."""
        data = GoodmanData(material=spring.material, wire_diameter=spring.wire_diameter,
                           load_type='torsion', number_cycles=int(spring.number_cycles))
        if isinstance(spring, CSG):  # its wire always carries at least the preload
            preload = spring.initial_force.to('N').magnitude
            force1, force2 = max(force1, preload), max(force2, preload)
        stresses = [spring.calculate_stress_at_position(force * ureg.N) for force in (force1, force2)]
        analyzer = GoodmanAnalyzer(data, shot_peening=spring.shot_peening)
        return float(analyzer.calculate_safety_factor(max(stresses), min(stresses)))

    def safety_factors(self, length1, length2) -> list[float]:
        """Return the fatigue safety factor of every single spring, in order,
        when the assembly works between two lengths."""
        lengths = [self._validate_length(length).magnitude for length in (length1, length2)]
        loads1, loads2 = (self._spring_loads(self, length) for length in lengths)
        return [self._safety_factor(spring, force1, force2)
                for (spring, force1), (_, force2) in zip(loads1, loads2)]

    def current_spring_length(self, force) -> tuple[Quantity, list[Quantity]]:
        """Return the total length and the length of each member under a force."""
        force = self._validate_force(force).magnitude
        length = float(self._length_at(self._load_curve(), force))
        return length * ureg.mm, self._member_lengths(length)

    def current_system_force(self, current_length) -> tuple[Quantity, list[Quantity]]:
        """Return the force and the length of each member at a total length."""
        length = self._validate_length(current_length).magnitude
        force = float(self._force_at(self._load_curve(), length))
        return force * ureg.N, self._member_lengths(length)

    @staticmethod
    def _validate_force(force) -> Quantity:
        force = force * ureg.N if isinstance(force, (int, float)) else force.to('N')
        if force.magnitude < 0:
            raise ValueError("The force cannot be negative.")
        return force

    def _validate_length(self, length) -> Quantity:
        length = length * ureg.mm if isinstance(length, (int, float)) else length.to('mm')
        tolerance = LENGTH_TOLERANCE * ureg.mm
        if length > self.free_length + tolerance:
            raise ValueError("The current length cannot be greater than the free length.")
        if length < self.solid_length - tolerance:
            raise ValueError("The current length cannot be smaller than the solid length.")
        return length
