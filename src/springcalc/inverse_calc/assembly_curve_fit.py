"""Fit the springs of an assembly to a target force-displacement curve.

The assembly given by the user is the starting point: how the springs are
arranged, and the material and end type of each one, are always kept.

Without a required safety factor, the diameters are kept too and only the
number of coils and the free length of every spring are adjusted. They are
enough to set what the curve depends on (the constant of each spring and its
travel until solid), whereas also releasing the diameters would give endless
springs with the same curve.

With `required_safety_factor` set in the assembly, that freedom is used to
make the springs strong enough:
  1. The curve is fitted with ideal springs, defined only by their constant
     and travel. This gives the constant and the forces each one needs.
  2. CompressionSpringInverseDesigner tries every standard wire diameter for
     those values. Designs under the required factor are discarded, and the
     one with the mean diameter closest to the original spring is kept (or
     the ones with the shortest solid length, if those do not fit).
  3. Coils and free lengths are fitted again with the chosen diameters, and
     the safety factors are checked on the real springs.
A nested assembly can have its own required factor; if it has none, it takes
the one of the assembly that contains it.

The curve has corners where a spring joins or becomes solid, so there are
local minima: a global search (differential evolution) is followed by a local
least-squares refinement. A tiny term pulls the solution towards the original
springs, which decides whatever the curve leaves open.
"""
import base64
import io
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
from matplotlib import pyplot as plt
from pint import Quantity
from scipy.optimize import differential_evolution, least_squares

from .conical_curve_comp_inv import load_target_curve
from .lineal_comp_inv import CompressionSpringInverseDesigner, Requirements
from ..assembly.opposing_spring import OpposingSprings
from ..assembly.spring_assembly import LENGTH_TOLERANCE, SpringAssembly
from ..lineal.compresion import CompressionSpring
from ..lineal.generic_compression import CompressionSpringGeneral
from ..lineal.constants import COMPRESSION_END_FACTORS
from ..lineal.plotting import interactive_backend
from ..pymodels.units import ureg

Assembly = Union[SpringAssembly, OpposingSprings]

REGULARIZATION = 1e-4   # pull towards the original springs, relative to the load error
TRAVEL_PENALTY = 10.0   # weight of the travel that the assembly cannot reach
INFEASIBLE = 1e3        # residual of a geometry that cannot be mounted
PRELOAD_THRESHOLD = 0.01  # load at zero displacement, relative to the maximum
SAFETY_MARGIN = 1.01    # designs aim slightly above, as the final fit moves the forces a little
DESIGN_ROUNDS = 4       # attempts to meet the safety factors after the final fit


@dataclass
class AssemblyCurveFit:
    """Result of the fit. `assembly` is a new object: the original one is not
    modified. `initial_travel` is how much the assembly is already compressed
    at zero displacement (0 unless the curve starts with a load)."""
    assembly: Assembly
    initial_travel: Quantity
    curve_rmse: Quantity
    curve_rmse_relative: float  # relative to the maximum target load
    target_displacement: np.ndarray
    target_load: np.ndarray
    simulated_load: np.ndarray
    # Fatigue safety factor of every single spring along the curve
    safety_factors: list = field(default_factory=list)

    def get_curve_graph(self, show=False):
        """Return a base64 PNG comparing the target and the fitted curves."""
        displacement = np.linspace(self.target_displacement.min(), self.target_displacement.max(), 300)
        load, _ = _simulate(self.assembly, None,
                            displacement + self.initial_travel.to('mm').magnitude)
        with interactive_backend(show):
            plt.figure()
            plt.plot(self.target_displacement, self.target_load, 'o', label='Target')
            plt.plot(displacement, load, label='Fitted')
            plt.title('Load vs Displacement Curve')
            plt.xlabel('Displacement (mm)')
            plt.ylabel('Load (N)')
            plt.legend()
            plt.grid(True)
            if show:
                plt.show()
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
            plt.close()
        return base64.b64encode(buf.getvalue()).decode()


def _members(assembly: Assembly) -> list:
    if isinstance(assembly, OpposingSprings):
        return [assembly.left, assembly.right]
    return assembly.springs


def _find_springs(assembly: Assembly) -> list:
    """All the different springs of an assembly. A spring object used in
    several places is a single one, so it stays the same everywhere."""
    found = {}
    for member in _members(assembly):
        if isinstance(member, CompressionSpringGeneral):
            raise ValueError("fit_assembly_to_curve only adjusts CompressionSpring members, "
                             "not CompressionSpringGeneral.")
        springs = [member] if isinstance(member, CompressionSpring) else _find_springs(member)
        found.update((id(spring), spring) for spring in springs)
    return list(found.values())


def _simulate(assembly: Assembly, spring_curve, travel: np.ndarray) -> tuple:
    """Return the loads at some travels (mm) and the unreachable travel (mm).
    `spring_curve` can replace the load curve of the single springs.

    In opposing springs the travel is the displacement of the part from its
    equilibrium position, and the load is the external force that causes it."""
    if isinstance(assembly, OpposingSprings):
        left, right = (SpringAssembly._member_curve(m, spring_curve) for m in _members(assembly))
        available = assembly.available_length.magnitude
        if not (left[1][-1] + right[1][-1] - LENGTH_TOLERANCE <= available
                <= left[1][0] + right[1][0] + LENGTH_TOLERANCE):
            return None, None  # the springs do not fit or are loose
        positions, net_forces = assembly._combine_curves(left, right, available)
        travels = positions - np.interp(0.0, net_forces[::-1], positions[::-1])
        loads = -net_forces
    else:
        loads, lengths = SpringAssembly._member_curve(assembly, spring_curve)
        travels = lengths[0] - lengths
    excess = max(travel.max() - travels[-1], travels[0] - travel.min(), 0.0)
    return np.interp(travel, travels, loads), excess


def _force_ranges(assembly: Assembly, spring_curve, travel: np.ndarray) -> list:
    """(spring, minimum force, maximum force) of every single spring along
    the curve. Forces only grow or shrink with travel, so both ends are enough."""
    if isinstance(assembly, OpposingSprings):
        left, right = (SpringAssembly._member_curve(m, spring_curve) for m in _members(assembly))
        positions, net_forces = assembly._combine_curves(left, right, assembly.available_length.magnitude)
        rest = np.interp(0.0, net_forces[::-1], positions[::-1])
        ends = [assembly._spring_loads(rest + x, spring_curve) for x in (travel.min(), travel.max())]
    else:
        free = SpringAssembly._member_curve(assembly, spring_curve)[1][0]
        ends = [assembly._spring_loads(assembly, free - x, spring_curve) for x in (travel.min(), travel.max())]
    return [(spring, min(f1, f2), max(f1, f2)) for (spring, f1), (_, f2) in zip(*ends)]


def _required_factors(assembly: Assembly, inherited: Optional[float] = None) -> dict:
    """Required safety factor of each spring (by id), or None."""
    required = assembly.required_safety_factor or inherited
    factors = {}
    for member in _members(assembly):
        new = ({id(member): required} if isinstance(member, CompressionSpring)
               else _required_factors(member, required))
        for key, value in new.items():  # a spring used twice takes the highest
            factors[key] = max(filter(None, (value, factors.get(key))), default=None)
    return factors


class _SpringModel:
    """Load curve of one spring from its number of coils and its travel until
    solid, with the same formulas as CompressionSpring but on plain numbers."""

    def __init__(self, spring: CompressionSpring, coils_bounds, max_free_length):
        self.spring = spring
        self.wire = spring.wire_diameter.to('mm').magnitude
        mean_diameter = spring.mean_diameter.to('mm').magnitude
        shear_modulus = spring.material.shear_modulus.to('MPa').magnitude
        self.constant_one_coil = shear_modulus * self.wire**4 / (8 * mean_diameter**3)
        factors = COMPRESSION_END_FACTORS[spring.type_of_end]
        self.coil_offset = factors['active_coils_offset']
        # The pitch must be greater than the wire diameter
        min_travel = (max(factors['length_factor'] - factors['inactive_coils'], 0) + 0.01) * self.wire
        min_coils = max(coils_bounds[0], self.coil_offset + 0.5)
        max_travel = max_free_length - min_coils * self.wire
        if coils_bounds[1] <= min_coils or max_travel <= min_travel:
            raise ValueError("No spring is possible within coils_bounds and max_free_length.")
        self.bounds = [(min_coils, coils_bounds[1]), (min_travel, max_travel)]
        self.start = [spring.nr_coils, (spring.free_length - spring.solid_length).to('mm').magnitude]

    def curve(self, nr_coils, travel):
        solid = nr_coils * self.wire
        constant = self.constant_one_coil / (nr_coils - self.coil_offset)
        return np.array([0.0, constant * travel]), np.array([solid + travel, solid])

    def build(self, nr_coils, travel) -> CompressionSpring:
        return _copy_spring(self.spring, self.spring.wire_diameter, self.spring.mean_diameter,
                            nr_coils, nr_coils * self.wire + travel)


class _IdealModel:
    """Spring defined only by its constant (as a logarithm) and its travel
    until solid. The solid length is the one of the original spring."""

    def __init__(self, spring: CompressionSpring, max_free_length, reference_constant):
        self.solid = min(spring.solid_length.to('mm').magnitude, max_free_length / 2)
        reference = np.log10(reference_constant)
        self.bounds = [(reference - 2, reference + 2), (0.01, max_free_length - self.solid)]
        self.start = [np.log10(spring.spring_constant.to('N/mm').magnitude),
                      (spring.free_length - spring.solid_length).to('mm').magnitude]

    def curve(self, log_constant, travel):
        return np.array([0.0, 10**log_constant * travel]), np.array([self.solid + travel, self.solid])


def _copy_spring(original, wire_diameter, mean_diameter, nr_coils, free_length) -> CompressionSpring:
    spring = CompressionSpring(original.material, wire_diameter,
                               type_of_end=original.type_of_end, coating=original.coating)
    spring.number_cycles = original.number_cycles
    spring.shot_peening = original.shot_peening
    spring.set_geometry(mean_diameter=mean_diameter, nr_coils=float(nr_coils), free_length=float(free_length))
    return spring


def _design_spring(spring, curve, force_range, required, coils_bounds, max_free_length,
                   compact=False) -> CompressionSpring:
    """Standard wire and mean diameter for the constant and travel of a load
    curve, with at least the required safety factor. Among the valid ones,
    the closest to the original mean diameter or the shortest when solid."""
    forces, lengths = curve
    travel = lengths[0] - lengths[1]
    constant = forces[1] / travel
    force_lo, force_hi = force_range
    if force_hi <= 0:
        return spring  # it never works, so there is nothing to design
    if force_hi - force_lo < 0.01 * force_hi:
        force_lo = 0.0  # the designer needs two different points
    target = required * SAFETY_MARGIN
    # The final free length is not known yet: only the rate and forces matter
    designer = CompressionSpringInverseDesigner(
        Requirements(material=spring.material, safety_factor=target,
                     length1=max_free_length - force_hi / constant, force1=force_hi,
                     length2=max_free_length - force_lo / constant, force2=force_lo),
        type_of_end=spring.type_of_end, number_cycles=int(spring.number_cycles),
        shot_peening=spring.shot_peening)
    try:
        candidates = designer.design().candidates
    except ValueError:
        candidates = []
    options = []
    for c in candidates:
        nr_coils = designer._active_coils(c.mean_diameter_mm, c.wire_diameter_mm) + designer._coil_offset
        if (c.valid and c.safety_factor >= target - 1e-6 and coils_bounds[0] <= nr_coils <= coils_bounds[1]
                and nr_coils * c.wire_diameter_mm + travel <= max_free_length):
            options.append((c.mean_diameter_mm, c.wire_diameter_mm, nr_coils))
    if not options:
        raise ValueError(f"No standard wire gives a spring of {constant:.2f} N/mm at {force_hi:.0f} N with a "
                         f"safety factor of {required}. Try a lower factor, more springs, or wider "
                         "coils_bounds and max_free_length.")
    original = spring.mean_diameter.to('mm').magnitude
    mean_diameter, wire, nr_coils = min(
        options, key=lambda option: option[1] * option[2] if compact else abs(option[0] - original))
    # Enough length for a valid pitch, whatever the end type; it is fitted later
    free_length = nr_coils * wire + max(travel, 2 * wire)
    return _copy_spring(spring, wire, mean_diameter, nr_coils, free_length)


def _rebuild(assembly: Assembly, new_springs: dict) -> Assembly:
    """Copy of an assembly with its springs replaced."""
    members = [new_springs[id(m)] if isinstance(m, CompressionSpring) else _rebuild(m, new_springs)
               for m in _members(assembly)]
    if isinstance(assembly, OpposingSprings):
        return OpposingSprings(left=members[0], right=members[1], total_length=assembly.total_length,
                               part_thickness=assembly.part_thickness,
                               required_safety_factor=assembly.required_safety_factor)
    return type(assembly)(springs=members, required_safety_factor=assembly.required_safety_factor)


def _load_curve_from_csv(csv_path) -> tuple:
    displacement, load = load_target_curve(csv_path)
    if not (np.isfinite(displacement).all() and np.isfinite(load).all()):
        raise ValueError("The curve has empty or invalid values.")
    if len(np.unique(displacement)) < 2:
        raise ValueError("The curve needs at least two different displacements.")
    if not np.any(load):
        raise ValueError("The curve has no load.")
    return displacement, load


class _CurveFitter:
    """Least-squares fit of the parameters of a set of spring models."""

    def __init__(self, assembly, displacement, load, preloaded, max_free_length, **search):
        self.assembly = assembly
        self.displacement, self.load = displacement, load
        self.preloaded = preloaded
        self.max_free_length = max_free_length
        self.search = search
        self.load_scale = np.abs(load).max()
        self.displacement_scale = np.abs(displacement).max()

    def fit(self, models: dict, initial_travel: float = 0.0) -> tuple:
        """`models` has a model for each spring (by id). Return the two
        parameters of each one and the initial travel."""
        keys = list(models)
        bounds = [bound for model in models.values() for bound in model.bounds]
        start = [value for model in models.values() for value in model.start]
        if self.preloaded:
            bounds.append((0.0, self.max_free_length))
            start.append(initial_travel)
        lower, upper = np.array(bounds, dtype=float).T
        start = np.clip(start, lower, upper)

        def residuals(x):
            curves = {key: models[key].curve(x[2 * i], x[2 * i + 1]) for i, key in enumerate(keys)}
            travel = self.displacement + (x[-1] if self.preloaded else 0.0)
            simulated, unreachable = _simulate(self.assembly, lambda s: curves[id(s)], travel)
            too_long = [max(curve[1][0] - self.max_free_length, 0.0) for curve in curves.values()]
            limits = TRAVEL_PENALTY * np.array(too_long) / self.max_free_length
            closeness = REGULARIZATION * (x - start) / (upper - lower)
            if simulated is None:
                return np.concatenate([np.full(len(self.load) + 1, INFEASIBLE), limits, closeness])
            error = (simulated - self.load) / self.load_scale / np.sqrt(len(self.load))
            return np.concatenate([error, [TRAVEL_PENALTY * unreachable / self.displacement_scale],
                                   limits, closeness])

        search = differential_evolution(lambda x: float(np.sum(residuals(x)**2)), bounds, x0=start,
                                        tol=1e-8, polish=False, **self.search)
        refined = [least_squares(residuals, x0, bounds=(lower, upper), x_scale=upper - lower)
                   for x0 in (search.x, start)]
        best = min(refined, key=lambda result: result.cost).x
        parameters = {key: best[2 * i:2 * i + 2] for i, key in enumerate(keys)}
        return parameters, float(best[-1]) if self.preloaded else 0.0

    def build(self, models: dict, parameters: dict, initial_travel: float) -> Assembly:
        """Real assembly with the fitted springs."""
        new_springs = {key: models[key].build(*parameters[key]) for key in models}
        try:
            fitted = _rebuild(self.assembly, new_springs)
        except ValueError as e:
            raise ValueError(f"No valid assembly found for this curve: {e}") from e
        _, unreachable = _simulate(fitted, None, self.displacement + initial_travel)
        if unreachable > 1e-3 * self.displacement_scale:
            raise ValueError(f"The fitted assembly becomes solid {unreachable:.2f} mm before the end of the curve. "
                             "Try other wire or mean diameters, or wider coils_bounds and max_free_length.")
        return fitted


def _fit_with_safety(fitter: _CurveFitter, springs: list, required: dict, coils_bounds, max_free_length) -> tuple:
    """Fit choosing also the wire and mean diameter of the springs that have a
    required safety factor (see the module docstring)."""
    reference_constant = fitter.load_scale / fitter.displacement_scale
    models = {id(s): (_IdealModel(s, max_free_length, reference_constant) if required[id(s)]
                      else _SpringModel(s, coils_bounds, max_free_length)) for s in springs}
    ideal = (models, *fitter.fit(models))
    try:
        return _design_rounds(fitter, springs, required, coils_bounds, max_free_length, *ideal, compact=False)
    except ValueError:
        # The springs closest to the original ones may be too long when solid
        return _design_rounds(fitter, springs, required, coils_bounds, max_free_length, *ideal, compact=True)


def _design_rounds(fitter, springs, required, coils_bounds, max_free_length,
                   models, parameters, initial_travel, compact) -> tuple:
    """Alternate the design of each spring for the forces it carries and the
    fit of the curve, until the real safety factors are met."""
    for _ in range(DESIGN_ROUNDS):
        curves = {key: models[key].curve(*parameters[key]) for key in models}
        travel = fitter.displacement + initial_travel
        ranges = {}
        for spring, low, high in _force_ranges(fitter.assembly, lambda s: curves[id(s)], travel):
            known = ranges.get(id(spring), (low, high))
            ranges[id(spring)] = (min(low, known[0]), max(high, known[1]))
        new_models = {}
        for spring in springs:
            key = id(spring)
            if required[key]:
                spring = _design_spring(spring, curves[key], ranges[key], required[key],
                                        coils_bounds, max_free_length, compact)
            new_models[key] = _SpringModel(spring, coils_bounds, max_free_length)
        models = new_models
        parameters, initial_travel = fitter.fit(models, initial_travel)
        fitted = fitter.build(models, parameters, initial_travel)
        factors = _safety_factors(fitted, fitter.displacement + initial_travel)
        reached = _required_factors(fitted)
        if all(factor >= (reached[id(s)] or 0) for s, factor in factors):
            return fitted, initial_travel
    raise ValueError("The required safety factor could not be reached while following the curve "
                     f"(best attempt: {', '.join(f'{factor:.2f}' for _, factor in factors)}).")


def _safety_factors(assembly: Assembly, travel: np.ndarray) -> list:
    return [(spring, SpringAssembly._safety_factor(spring, low, high))
            for spring, low, high in _force_ranges(assembly, None, travel)]


def fit_assembly_to_curve(assembly: Assembly, csv_path,
                          coils_bounds: tuple = (3.0, 30.0),
                          max_free_length=None,
                          preloaded: Optional[bool] = None,
                          maxiter: int = 300,
                          popsize: int = 15,
                          seed: Optional[int] = 0) -> AssemblyCurveFit:
    """Adjust the springs of an assembly so that its load curve matches the
    one in a CSV. The coils and free lengths are always adjusted; the wire
    (standard sizes) and mean diameters, only if the assembly has a
    `required_safety_factor`.

    Args:
        assembly: SeriesSprings, ParallelSprings (nested or not) or
            OpposingSprings, made only of CompressionSpring. It is not modified.
        csv_path: CSV with `displacement` (mm) and `load` or `force` (N) columns. The
            displacement starts at the free length; for OpposingSprings, at
            the equilibrium position, and the load is the external force.
        coils_bounds: Minimum and maximum number of coils of each spring.
        max_free_length: Maximum free length of each spring (mm). By default,
            three times the longest of the springs and the target displacement.
        preloaded: Whether the assembly is already compressed at zero
            displacement, by an amount that is also fitted. By default, only
            if the curve starts at zero displacement with a load.
        maxiter, popsize, seed: Settings of the global search.
    """
    if not isinstance(assembly, (SpringAssembly, OpposingSprings)):
        raise ValueError("The assembly must be SeriesSprings, ParallelSprings or OpposingSprings.")
    displacement, load = _load_curve_from_csv(csv_path)
    load_scale = np.abs(load).max()
    if preloaded is None:
        preloaded = bool(displacement[0] == 0 and abs(load[0]) > PRELOAD_THRESHOLD * load_scale)

    springs = _find_springs(assembly)
    if max_free_length is None:
        longest = max(s.free_length.to('mm').magnitude for s in springs)
        max_free_length = 3 * max(longest, np.abs(displacement).max())
    elif isinstance(max_free_length, Quantity):
        max_free_length = max_free_length.to('mm').magnitude

    fitter = _CurveFitter(assembly, displacement, load, preloaded, max_free_length,
                          maxiter=maxiter, popsize=popsize, seed=seed)
    required = _required_factors(assembly)
    if any(required.values()):
        fitted, initial_travel = _fit_with_safety(fitter, springs, required, coils_bounds, max_free_length)
    else:
        models = {id(s): _SpringModel(s, coils_bounds, max_free_length) for s in springs}
        parameters, initial_travel = fitter.fit(models)
        fitted = fitter.build(models, parameters, initial_travel)

    travel = displacement + initial_travel
    simulated, _ = _simulate(fitted, None, travel)
    rmse = float(np.sqrt(np.mean((simulated - load)**2)))
    return AssemblyCurveFit(assembly=fitted, initial_travel=initial_travel * ureg.mm,
                            curve_rmse=rmse * ureg.N, curve_rmse_relative=rmse / load_scale,
                            target_displacement=displacement, target_load=load, simulated_load=simulated,
                            safety_factors=[factor for _, factor in _safety_factors(fitted, travel)])
