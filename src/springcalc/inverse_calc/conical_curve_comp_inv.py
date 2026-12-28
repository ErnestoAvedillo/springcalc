"""Inverse design of a linearly-tapered (diameter and pitch) conical
compression spring that fits a full target force-vs-displacement curve,
instead of just two (length, force) points.

The point-based designer (conical_comp_inv.py) assumes both given
points sit in the pre-contact linear regime, which lets the rate, free
length and safety factor be solved for algebraically. A full curve doesn't
get that assumption for free: its shape -- in particular the progressive
stiffening once coils start touching -- is exactly what reveals the taper,
so there's no closed form. Instead, wire diameter, free length, and the
start/end diameter and pitch are fit by regression: simulate each candidate
geometry's force-deflection curve and minimize its RMSE against the target
curve. The safety factor target enters the same objective as a soft
(weighted) term rather than a hard constraint, since matching the curve
shape may leave no exact freedom to also hit it.

Regression uses scipy.optimize.differential_evolution (global, derivative-
free, handles the bounded 6-parameter search without needing gradients --
comparable in spirit to the CMA-ES search in src/tmp/spring_inverse.py's
general N-control-point version, but scipy-only, no extra dependency).

Why the search doesn't call CompressionSpringGeneral.simulate_progressive_
compression directly: that method (via get_h_theta_development) solves the
winding-angle <-> axial-position mapping with one fsolve call per
discretization point, because it has to support an arbitrary f_mean_diameter/f_pitch.
Measured at only 30 points/20 steps -- already a coarse search resolution --
a single call took ~9 seconds, which would make a several-thousand-
evaluation regression take hours. But D(h) and p(h) are linear here, so that
mapping has a closed form (see _theta_h_closed_form): p(h) linear in h makes
theta(h) = integral 2*pi/p(h) dh a log, invertible with exp -- no root
solve needed. _fast_progressive_compression reuses that closed form together
with the same per-step contact-detection logic as the general method
(oblique coil-to-coil collision, floor contact, flexibility-weighted
cumulative deformation), so it is a faithful simulation of this specific
(linear-taper) geometry, just without paying for generality it doesn't need.
It's used only inside the search; the returned design is still built and
verified with the real, general CompressionSpringGeneral machinery, so
everything reported to the caller comes from the unmodified library code.
The optimizer's continuous wire diameter is snapped to the nearest standard
size and the remaining parameters are locally re-fit around it before that
final build.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from pint import Quantity
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import differential_evolution, minimize

from .conical_comp_inv import _pitch_integral, linear_profile
from .lineal_comp_inv import _shear_stress
from ..lineal.constants import COMPRESSION_SPRING_END_TYPES
from ..lineal.constants import OPEN_GROUND
from ..lineal.generic_compression import CompressionSpringGeneral
from ..lineal.goodman import GoodmanAnalyzer, GoodmanData
from ..pymodels.material import Material
from ..pymodels.units import ureg
from ..pymodels.wire_characteristics import get_standard_wire_diameters


@dataclass
class CompressionCurveRequirements:
    """User-facing design brief for the curve-fitting designer: a material,
    a target fatigue safety factor (entered as a soft term, see module
    docstring), and a CSV path holding the target force-displacement curve
    to reproduce."""
    material: Material
    safety_factor: float
    csv_path: str


def load_target_curve(csv_path: str) -> tuple:
    """Read a `displacement,load` CSV (mm, N) and return sorted arrays.
    The load column can also be called `force`.
    `displacement` is travel from the free (unloaded) length, i.e.
    free_length - length -- so it doesn't depend on the (not yet known)
    free length the way an absolute position would."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    if "load" not in df.columns:
        df = df.rename(columns={"force": "load"})
    missing = {"displacement", "load"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV at {csv_path} is missing required column(s): {sorted(missing)}")
    df = df.sort_values("displacement")
    return df["displacement"].to_numpy(dtype=float), df["load"].to_numpy(dtype=float)


def _theta_h_closed_form(pitch_start_mm: float, pitch_end_mm: float, free_length_mm: float,
                         num_points: int) -> tuple:
    """thetas and h(theta) for a linear pitch profile p(h) = pitch_start +
    slope*h, from theta(h) = integral_0^h 2*pi/p(s) ds = (2*pi/slope) *
    ln(p(h)/pitch_start), inverted to h(theta) = (pitch_start/slope) *
    (exp(slope*theta/(2*pi)) - 1). The slope~0 case (constant pitch) is the
    limit of that formula, theta = 2*pi*h/pitch_start."""
    # Constant-pitch degenerate case: the general log/exp formula below has a
    # 0/0 at slope=0 (both theta_max and zs would divide by it), so use the
    # simple linear theta<->z relationship that is its limit instead.
    slope = (pitch_end_mm - pitch_start_mm) / free_length_mm
    if abs(slope) < 1e-9:
        theta_max = 2 * np.pi * free_length_mm / pitch_start_mm
        thetas = np.linspace(0.0, theta_max, num_points)
        zs = pitch_start_mm * thetas / (2 * np.pi)
    else:
        # theta_max is theta(free_length_mm) from the closed form; thetas is
        # then sampled uniformly in the winding angle (not in z), matching
        # how the general (fsolve-based) method discretizes, so downstream
        # per-turn indexing (points_per_turn) lines up the same way.
        theta_max = (2 * np.pi / slope) * np.log(pitch_end_mm / pitch_start_mm)
        thetas = np.linspace(0.0, theta_max, num_points)
        zs = (pitch_start_mm / slope) * (np.exp(slope * thetas / (2 * np.pi)) - 1.0)
    # Numerical noise near the endpoints could push zs a hair outside
    # [0, free_length_mm]; clip since the physical spring can't extend past
    # its own axial extent.
    return thetas, np.clip(zs, 0.0, free_length_mm)


def _fast_progressive_compression(wire_diameter_mm: float, diameter_start_mm: float, diameter_end_mm: float,
                                  pitch_start_mm: float, pitch_end_mm: float, free_length_mm: float,
                                  shear_modulus_mpa: float, max_deflection_mm: float,
                                  steps: int, num_points: int) -> tuple:
    """Same contact-aware stepping algorithm as VariableLinealSpring.
    simulate_progressive_compression, but fed a closed-form (thetas, zs_free)
    instead of one numerically solved per point -- see module docstring."""
    # Discretize the coil into num_points winding-angle samples using the
    # closed-form theta<->z mapping (no per-point fsolve, see module
    # docstring), and get each sample's local diameter/radius from the
    # linear diameter profile evaluated at its free-length axial position.
    thetas, zs_free = _theta_h_closed_form(pitch_start_mm, pitch_end_mm, free_length_mm, num_points)
    diameters = diameter_start_mm + (diameter_end_mm - diameter_start_mm) * zs_free / free_length_mm
    radii = diameters / 2.0

    # How many discretization points make up one full turn (2*pi of winding
    # angle), used below to compare each point against the point exactly one
    # turn above it -- i.e. the coil surface it would collide with.
    dtheta = thetas[1] - thetas[0] if len(thetas) > 1 else 1.0
    points_per_turn = max(int(round((2 * np.pi) / dtheta)), 1) if dtheta > 0 else num_points

    # Step the spring down from free length in fixed deflection increments,
    # tracking cumulative axial displacement per point (delta_y) and the
    # resulting force, the same incremental contact-detection scheme as
    # VariableLinealSpring.simulate_progressive_compression.
    deflection_step = max_deflection_mm / steps
    delta_y = np.zeros_like(zs_free)
    current_force = 0.0
    deflection_history = [0.0]
    force_history = [0.0]

    for step in range(1, steps + 1):
        # A point is "active" (still flexing, contributing compliance) unless
        # it has gone rigid this step -- either because it has jammed against
        # the coil one turn above it, or because it has bottomed out on the
        # floor. Both conditions are re-evaluated every step since contact
        # progresses gradually up the taper as deflection increases.
        is_active = np.ones_like(thetas)
        for i in range(len(thetas) - points_per_turn):
            i_sup = i + points_per_turn
            # Actual (post-deformation) axial gap between this point and the
            # point one turn above it.
            z_inf_actual = zs_free[i] - delta_y[i]
            z_sup_actual = zs_free[i_sup] - delta_y[i_sup]
            pz_actual = abs(z_sup_actual - z_inf_actual)
            # Radial offset between the two coils at this location (nonzero
            # because the diameter tapers along the spring).
            delta_r = abs(radii[i_sup] - radii[i])
            if delta_r < wire_diameter_mm:
                # Two coils of finite wire thickness with a radial offset
                # delta_r can approach only until their centerlines are
                # wire_diameter_mm apart in 3-D (oblique contact); the axial
                # component of that minimum separation is this pz_limit
                # (Pythagoras: wire_diameter_mm^2 = delta_r^2 + pz_limit^2).
                pz_limit = np.sqrt(max(wire_diameter_mm**2 - delta_r**2, 0.0))
                if pz_actual <= pz_limit:
                    # Contact reached: freeze every point from i to i_sup
                    # (the whole turn between the two contacting points),
                    # since it can no longer accept further axial deflection.
                    is_active[i:i_sup + 1] = 0.0

        # Floor contact: any point (other than the fixed end at index 0)
        # that has been pushed to or past z=0 has bottomed out and stops
        # flexing.
        z_actual = zs_free - delta_y
        touches_floor = z_actual <= 0.0
        touches_floor[0] = False
        is_active[touches_floor] = 0.0

        # Local torsional flexibility per unit winding angle (inverse of the
        # local torsional stiffness, from the standard helical-spring
        # formula), zeroed out wherever the point is no longer active so it
        # contributes no further compliance this step.
        local_flexibility = (8 * diameters**3) / (shear_modulus_mpa * (wire_diameter_mm**4) * 2 * np.pi)
        active_flexibility = local_flexibility * is_active
        # Integrating the local flexibility over the winding angle gives the
        # spring's overall instantaneous flexibility (1/k_inst); coils that
        # went inactive this step effectively drop out of the series-spring
        # model, which is exactly how contact stiffens a real coil spring.
        total_flex = np.trapezoid(active_flexibility, thetas)

        k_inst = float('inf') if total_flex <= 1e-9 else 1.0 / total_flex
        if k_inst != float('inf'):
            # Force increment from this step's instantaneous rate (small-step
            # linearization of a piecewise-changing stiffness).
            current_force += k_inst * deflection_step
            # Distribute this step's deflection across still-active points in
            # proportion to their share of the total flexibility (a stiffer,
            # i.e. less flexible, point takes less of the deflection) --
            # matching how a series arrangement of springs with different
            # compliances shares an applied displacement. deformation_factor
            # integrates (cumulative_trapezoid) to give each point's share of
            # the *cumulative* deflection up to that winding angle.
            deformation_factor = active_flexibility / total_flex
            cumulative_deformation = cumulative_trapezoid(deformation_factor, thetas, initial=0.0)
            delta_y = delta_y + cumulative_deformation * deflection_step

        deflection_history.append(step * deflection_step)
        force_history.append(current_force)
        if k_inst == float('inf'):
            # Every point has gone rigid (fully solid-packed or floored):
            # further deflection is impossible, so the simulation stops
            # early rather than iterating uselessly to `steps`.
            break

    return np.array(deflection_history), np.array(force_history)


@dataclass
class ConicalCurveInverseDesign:
    """The winning design: a fully built, verified `CompressionSpringGeneral`
    plus the fit quality (curve_rmse / curve_rmse_relative, comparing the
    real simulated curve to the target) and both curves for plotting/
    inspection (target_* vs simulated_*)."""
    spring: CompressionSpringGeneral
    wire_diameter: Quantity
    diameter_start: Quantity
    diameter_end: Quantity
    pitch_start: Quantity
    pitch_end: Quantity
    free_length: Quantity
    nr_coils: float
    solid_length: Quantity
    pretension_load: Quantity
    safety_factor: float
    safety_factor_target: float
    curve_rmse: Quantity
    curve_rmse_relative: float
    target_displacement: np.ndarray
    target_load: np.ndarray
    simulated_displacement: np.ndarray
    simulated_load: np.ndarray

    @property
    def safety_factor_error(self) -> float:
        """Positive means the design is more conservative (safer) than
        requested; negative means it falls short of the target."""
        return self.safety_factor - self.safety_factor_target


# Objective value given to a candidate whose solid length exceeds the
# requested maximum: far above any feasible design's score (normalized RMSE +
# safety-factor error + soft penalties), but below the 1e6 used for failed
# evaluations, and growing with the excess so the optimizer is still steered
# back towards the feasible region rather than seeing a flat plateau.
_SOLID_LENGTH_VIOLATION_BASE = 1e4


def _optional_mm(value) -> Optional[float]:
    """None stays None; a Quantity is converted to mm; a number is taken as mm."""
    if value is None:
        return None
    if isinstance(value, Quantity):
        return float(value.to('mm').magnitude)
    return float(value)


def _solid_length_violation(solid_length_mm: float, max_solid_length_mm: Optional[float]) -> Optional[float]:
    """Objective value for a candidate breaking the max solid length
    constraint, or None if it satisfies it (or there is no limit)."""
    if max_solid_length_mm is None or solid_length_mm <= max_solid_length_mm:
        return None
    return _SOLID_LENGTH_VIOLATION_BASE + (solid_length_mm - max_solid_length_mm)


def check_max_solid_length(spring, max_solid_length_mm: Optional[float]) -> None:
    """Raise ValueError if the final, real spring's solid length exceeds
    the requested maximum (e.g. because snapping the wire to a standard
    diameter pushed it over, or no feasible geometry exists within the
    other bounds)."""
    if max_solid_length_mm is None:
        return
    solid_length_mm = float(spring.calculate_solid_length().to('mm').magnitude)
    if solid_length_mm > max_solid_length_mm + 1e-9:
        raise ValueError(
            f"No design found with solid length <= {max_solid_length_mm:.3f} mm: the best "
            f"design has a solid length of {solid_length_mm:.3f} mm. Relax max_solid_length "
            f"or widen the other bounds (wire_diameter_bounds, diameter_bounds, pitch_bounds, "
            f"free_length_margin).")


class ConicalCurveCompressionSpringInverseDesigner:
    """Fit a linearly-tapered (diameter and pitch) compression spring's wire
    diameter, free length, and diameter/pitch profile to a full target
    force-vs-displacement curve, with the safety factor target as a soft
    term in the same regression rather than a hard constraint."""

    def __init__(self, requirements: CompressionCurveRequirements,
                 type_of_end: str = COMPRESSION_SPRING_END_TYPES[OPEN_GROUND],
                 spring_index_bounds: tuple = (4.5, 12.0),
                 wire_diameter_bounds: tuple = (0.3, 10.0),
                 diameter_bounds: tuple = (3.0, 150.0),
                 pitch_bounds: tuple = (0.3, 40.0),
                 free_length_margin: tuple = (1.05, 3.0),
                 min_coils: float = 2.0,
                 safety_factor_weight: float = 1.0,
                 penalty_weight: float = 0.05,
                 search_num_points: int = 60,
                 search_steps: int = 60,
                 final_num_points: int = 500,
                 final_steps: int = 500,
                 maxiter: int = 60,
                 popsize: int = 15,
                 seed: Optional[int] = None,
                 number_cycles: int = 1_000_000,
                 shot_peening: bool = False,
                 max_solid_length=None):
        """Initialize the inverse designer with the given requirements and search parameters.

        Args:
            requirements (CompressionCurveRequirements): The target curve and material requirements.
            type_of_end (str): The type of spring end.
            spring_index_bounds (tuple): Bounds for the spring index.
            wire_diameter_bounds (tuple): Bounds for the wire diameter.
            diameter_bounds (tuple): Bounds for the spring diameter.
            pitch_bounds (tuple): Bounds for the pitch.
            free_length_margin (tuple): Margin for the free length.
            min_coils (float): Minimum number of coils.
            safety_factor_weight (float): Weight for the safety factor in the objective.
            penalty_weight (float): Weight for the penalty in the objective.
            search_num_points (int): Number of points for the search phase.
            search_steps (int): Number of steps for the search phase.
            final_num_points (int): Number of points for the final phase.
            final_steps (int): Number of steps for the final phase.
            maxiter (int): Maximum number of iterations for the optimizer.
            popsize (int): Population size for the optimizer.
            seed (Optional[int]): Random seed for reproducibility.
            number_cycles (int): Number of load cycles for fatigue analysis.
            shot_peening (bool): Whether the spring is shot peened.
            max_solid_length (Quantity | float | None): Maximum allowed solid
                length (a `Quantity`, or a plain number in mm). A hard
                constraint: candidates exceeding it are rejected during the
                search, and `design()` raises ValueError if the final spring
                still exceeds it. None (default) means no limit.
        """
        self.max_solid_length_mm = _optional_mm(max_solid_length)
        self.material = requirements.material
        self.safety_factor_target = requirements.safety_factor
        self.type_of_end = type_of_end
        self.spring_index_bounds = spring_index_bounds
        self.wire_diameter_bounds = wire_diameter_bounds
        self.diameter_bounds = diameter_bounds
        self.pitch_bounds = pitch_bounds
        self.free_length_margin = free_length_margin
        self.min_coils = min_coils
        self.safety_factor_weight = safety_factor_weight
        self.penalty_weight = penalty_weight
        self.search_num_points = search_num_points
        self.search_steps = search_steps
        self.final_num_points = final_num_points
        self.final_steps = final_steps
        self.maxiter = maxiter
        self.popsize = popsize
        self.seed = seed
        self.number_cycles = number_cycles
        self.shot_peening = shot_peening
        self.shear_modulus_mpa = self.material.shear_modulus.to('MPa').magnitude

        self.target_displacement, self.target_load = load_target_curve(requirements.csv_path)
        if len(self.target_displacement) < 2:
            raise ValueError("The target curve must have at least two points")
        # Scale RMSE by the typical target load magnitude so norm_rmse is a
        # unitless relative error, comparable across curves of very
        # different force ranges (and combinable with the safety-factor
        # error term in the same objective without one dominating on units
        # alone). The 1e-6 floor guards against a near-all-zero target curve.
        self._target_load_scale = max(float(np.mean(np.abs(self.target_load))), 1e-6)
        self._analyzer_cache: dict = {}

    def _analyzer(self, wire_diameter_mm: float) -> GoodmanAnalyzer:
        """Build (or reuse) the Goodman fatigue analyzer for a wire
        diameter. Constructing one involves a materials lookup (surface
        finish factor etc.) that only depends on diameter, so caching avoids
        repeating it for every one of the many evaluations the optimizer
        makes at the same candidate diameter.
        Parameters:
            wire_diameter_mm (float): The wire diameter in millimeters.

        Returns:
            GoodmanAnalyzer: The cached or newly created Goodman fatigue analyzer.
        """
        # RMa lookup only depends on wire diameter; cache analyzers across
        # the (many) evaluations at the same diameter within one search.
        cached = self._analyzer_cache.get(wire_diameter_mm)
        if cached is None:
            goodman_data = GoodmanData(material=self.material, wire_diameter=wire_diameter_mm,
                                       load_type='torsion', number_cycles=int(self.number_cycles))
            cached = GoodmanAnalyzer(goodman_data, shot_peening=self.shot_peening)
            self._analyzer_cache[wire_diameter_mm] = cached
        return cached

    def _build_spring(self, wire_diameter_mm: float, diameter_start_mm: float, diameter_end_mm: float,
                      pitch_start_mm: float, pitch_end_mm: float, free_length_mm: float) -> CompressionSpringGeneral:
        """Construct the real, general-purpose CompressionSpringGeneral for
        a given geometry. Used only once the search is done (building the
        final, reported design) -- the search itself uses the much cheaper
        _fast_progressive_compression instead."""
        spring = CompressionSpringGeneral(material=self.material, wire_diameter=wire_diameter_mm * ureg.mm)
        spring.number_cycles = self.number_cycles
        spring.shot_peening = self.shot_peening
        spring.set_geometry(
            f_mean_diameter=linear_profile(diameter_start_mm, diameter_end_mm, free_length_mm),
            f_pitch=linear_profile(pitch_start_mm, pitch_end_mm, free_length_mm),
            free_length=free_length_mm * ureg.mm,
            type_of_end=self.type_of_end,
        )
        return spring

    def _geometry_penalty(self, wire_diameter_mm: float, diameter_start_mm: float, diameter_end_mm: float,
                          pitch_start_mm: float, pitch_end_mm: float, nr_coils: float,
                          solid_length_mm: float, shortest_length_mm: float) -> float:
        """Soft constraints added to the regression objective so the
        optimizer is steered away from geometries that fit the curve well
        numerically but aren't sound springs: spring index (D/d) kept inside
        bounds at both ends of the taper, pitch never smaller than the wire
        (coils touching already at free length), enough coils to be a real
        spring, and a solid length that doesn't already reach the shortest
        length the target curve exercises. Each violation is squared so the
        penalty grows smoothly from zero at the boundary (as opposed to a
        hard reject), which keeps the objective differentiable-ish for
        Nelder-Mead's local refinement step.
        Parameters:
            wire_diameter_mm (float): The wire diameter in millimeters.
            diameter_start_mm (float): The starting diameter of the spring in millimeters.
            diameter_end_mm (float): The ending diameter of the spring in millimeters.
            pitch_start_mm (float): The starting pitch of the spring in millimeters.
            pitch_end_mm (float): The ending pitch of the spring in millimeters.
            nr_coils (float): The number of coils in the spring.
            solid_length_mm (float): The solid length of the spring in millimeters.
            shortest_length_mm (float): The shortest length the target curve exercises in millimeters.

        Returns:
            float: The geometry penalty for the given spring parameters.
        """
        c_lo, c_hi = self.spring_index_bounds
        penalty = 0.0
        for diameter_mm in (diameter_start_mm, diameter_end_mm):
            spring_index = diameter_mm / wire_diameter_mm
            penalty += max(0.0, c_lo - spring_index) ** 2
            penalty += max(0.0, spring_index - c_hi) ** 2
        for pitch_mm in (pitch_start_mm, pitch_end_mm):
            penalty += max(0.0, wire_diameter_mm - pitch_mm) ** 2
        penalty += max(0.0, self.min_coils - nr_coils) ** 2
        penalty += max(0.0, solid_length_mm - shortest_length_mm) ** 2
        return penalty * self.penalty_weight

    def _evaluate(self, x, num_points: int, steps: int) -> float:
        """Objective function minimized by the search: how well one
        candidate (wire diameter, free length, diameter/pitch taper)
        reproduces the target curve, adjusted by how close it lands to the
        safety-factor target and penalized for implausible geometry. Lower
        is better; any failure (e.g. an exception from a degenerate
        geometry) is scored as a large constant so the optimizer treats it
        as clearly worse than any successful evaluation, without crashing
        the search.
        Parameters:
            x (list): The candidate design variables [wire_diameter_mm, 
            free_length_mm, diameter_start_mm, diameter_end_mm, pitch_start_mm,
            pitch_end_mm].
            num_points (int): The number of points for the search phase.
            steps (int): The number of steps for the search phase.

        Returns:
            float: The objective function value for the given candidate design.
        """
        wire_diameter_mm, free_length_mm, diameter_start_mm, diameter_end_mm, pitch_start_mm, pitch_end_mm = x
        try:
            deflection, force = _fast_progressive_compression(
                wire_diameter_mm, diameter_start_mm, diameter_end_mm, pitch_start_mm, pitch_end_mm,
                free_length_mm, self.shear_modulus_mpa, free_length_mm, steps, num_points)
            # Resample the simulated curve at the target's own displacement
            # points (curves may be discretized differently / have unequal
            # length) so the RMSE compares like-for-like.
            predicted_load = np.interp(self.target_displacement, deflection, force)
            # The simulator always starts at force=0 at displacement=0, but a
            # target curve measured with a preload (e.g. an assembly
            # pretension, or displacement counted from something other than
            # the true unloaded free length) won't. Rather than adding a 7th
            # search dimension, the vertical offset that minimizes this
            # candidate's SSE against the target has a closed form (the mean
            # residual, like a regression intercept); clamped at 0 since a
            # compression spring's preload can't be negative.
            pretension_offset = max(float(np.mean(self.target_load - predicted_load)), 0.0)
            predicted_load = predicted_load + pretension_offset
            rmse = float(np.sqrt(np.mean((predicted_load - self.target_load) ** 2)))
            norm_rmse = rmse / self._target_load_scale

            # Critical-section stress at the shortest (max target load) and
            # longest (min target load) working lengths, using the local
            # diameter and the load read off the simulated curve there --
            # matching how CompressionSpringGeneral.calculate_stress_at_
            # position evaluates it (see module docstring).
            length_hi = free_length_mm - float(self.target_displacement.max())
            length_lo = free_length_mm - float(self.target_displacement.min())
            load_hi = float(np.interp(self.target_displacement.max(), deflection, force)) + pretension_offset
            load_lo = float(np.interp(self.target_displacement.min(), deflection, force)) + pretension_offset
            diameter_hi = diameter_start_mm + (diameter_end_mm - diameter_start_mm) * length_hi / free_length_mm
            diameter_lo = diameter_start_mm + (diameter_end_mm - diameter_start_mm) * length_lo / free_length_mm
            stress_hi = _shear_stress(diameter_hi, wire_diameter_mm, load_hi)
            stress_lo = _shear_stress(diameter_lo, wire_diameter_mm, load_lo)
            safety_factor = self._analyzer(wire_diameter_mm).calculate_safety_factor(stress_hi, stress_lo)
            safety_factor_error = abs(safety_factor - self.safety_factor_target)

            nr_coils = (free_length_mm / pitch_start_mm) * _pitch_integral(pitch_end_mm / pitch_start_mm)
            diameter_spread = abs(diameter_start_mm - diameter_end_mm)
            fully_telescoped = diameter_spread >= nr_coils * wire_diameter_mm
            solid_length_mm = wire_diameter_mm if fully_telescoped else nr_coils * wire_diameter_mm
            violation = _solid_length_violation(solid_length_mm, self.max_solid_length_mm)
            if violation is not None:
                return violation
            penalty = self._geometry_penalty(wire_diameter_mm, diameter_start_mm, diameter_end_mm,
                                             pitch_start_mm, pitch_end_mm, nr_coils,
                                             solid_length_mm, length_hi)

            return norm_rmse + self.safety_factor_weight * safety_factor_error + penalty
        except Exception:
            return 1e6

    def design(self) -> ConicalCurveInverseDesign:
        """Run the two-stage regression (global search, then a local polish
        around the nearest standard wire diameter) and return the best
        design, rebuilt and re-verified with the real spring machinery."""
        max_displacement = float(self.target_displacement.max())
        margin_lo, margin_hi = self.free_length_margin
        # free_length must exceed the target curve's max displacement (the
        # spring can't be compressed past its own free length); the margin
        # bounds set how much longer it's allowed to be, since a longer free
        # length spreads the same coils over more length and changes the
        # rate independently of the diameter/pitch taper.
        bounds = [
            self.wire_diameter_bounds,
            (max_displacement * margin_lo, max_displacement * margin_hi),
            self.diameter_bounds,
            self.diameter_bounds,
            self.pitch_bounds,
            self.pitch_bounds,
        ]

        # Global, derivative-free search over the full 6-parameter space
        # using the fast closed-form simulation (search_num_points/
        # search_steps -- coarse, since this runs thousands of times).
        result = differential_evolution(
            lambda x: self._evaluate(x, self.search_num_points, self.search_steps),
            bounds, maxiter=self.maxiter, popsize=self.popsize, seed=self.seed,
        )
        (wire_diameter_mm, free_length_mm, diameter_start_mm,
         diameter_end_mm, pitch_start_mm, pitch_end_mm) = result.x

        # Snap to a manufacturable wire diameter, then locally re-fit the
        # remaining continuous parameters around it.
        standard_diameters = get_standard_wire_diameters()
        wire_diameter_mm = min(standard_diameters, key=lambda d: abs(d - wire_diameter_mm))

        def objective_fixed_diameter(y):
            return self._evaluate([wire_diameter_mm, *y], self.search_num_points, self.search_steps)

        # Local polish (Nelder-Mead) recovers the fit quality lost by
        # snapping the diameter to a discrete standard size, by re-optimizing
        # the remaining continuous parameters (free length, taper, pitch)
        # around the differential_evolution result.
        refined = minimize(objective_fixed_diameter,
                           x0=[free_length_mm, diameter_start_mm, diameter_end_mm, pitch_start_mm, pitch_end_mm],
                           method='Nelder-Mead', bounds=bounds[1:])
        if refined.success:
            free_length_mm, diameter_start_mm, diameter_end_mm, pitch_start_mm, pitch_end_mm = refined.x

        # From here on, everything is computed with the real, general,
        # contact-aware CompressionSpringGeneral (final_num_points/
        # final_steps -- fine resolution, since this only runs once), so the
        # reported curve, stresses and safety factor come from the
        # unmodified library machinery rather than the search's fast
        # approximation.
        spring = self._build_spring(wire_diameter_mm, diameter_start_mm, diameter_end_mm,
                                    pitch_start_mm, pitch_end_mm, free_length_mm)
        spring.calculate_spring_properties(num_points=self.final_num_points)
        check_max_solid_length(spring, self.max_solid_length_mm)
        deflection_history, force_history, _ = spring.simulate_progressive_compression(
            max_deflection=free_length_mm * ureg.mm, steps=self.final_steps, num_points=self.final_num_points)
        predicted_load = np.interp(self.target_displacement,
                                   deflection_history.to('mm').magnitude,
                                   force_history.to('N').magnitude)
        # Same closed-form preload fit as _evaluate, but against the final,
        # real-machinery curve. Setting it on the spring itself (rather than
        # just folding it into this method's own rmse/report) makes every
        # downstream consumer -- add_load_position below, and anything the
        # caller does with `spring` afterwards -- agree with the reported
        # curve_rmse instead of silently ignoring the preload.
        pretension_offset = max(float(np.mean(self.target_load - predicted_load)), 0.0)
        spring.initial_force = pretension_offset * ureg.N
        predicted_load = predicted_load + pretension_offset
        rmse = float(np.sqrt(np.mean((predicted_load - self.target_load) ** 2)))
        norm_rmse = rmse / self._target_load_scale

        # Register every point of the target curve (not just its two
        # extremes) with the real spring, so its own stress-at-position
        # machinery (not the search's approximation) supplies both the
        # reported safety factor and the full set of points a later report
        # can list/plot. Cheap despite the loop: add_load_position ->
        # calculate_load_at_position always simulates with the same
        # (free_length, steps=500) key, so only the first call pays for the
        # simulation and the rest hit VariableLinealSpring's single-entry
        # cache. Loads/stresses it reports now include spring.initial_force,
        # so they track the target CSV's own (pretensioned) values instead
        # of the bare model curve.
        for displacement_mm in self.target_displacement:
            spring.add_load_position((free_length_mm - float(displacement_mm)) * ureg.mm)
        safety_factor = self._analyzer(wire_diameter_mm).calculate_safety_factor(
            spring.get_stress_max(), spring.get_stress_min())

        return ConicalCurveInverseDesign(
            spring=spring,
            wire_diameter=spring.wire_diameter,
            diameter_start=diameter_start_mm * ureg.mm,
            diameter_end=diameter_end_mm * ureg.mm,
            pitch_start=pitch_start_mm * ureg.mm,
            pitch_end=pitch_end_mm * ureg.mm,
            free_length=spring.free_length,
            nr_coils=spring.nr_coils,
            solid_length=spring.calculate_solid_length(),
            pretension_load=spring.initial_force,
            safety_factor=safety_factor,
            safety_factor_target=self.safety_factor_target,
            curve_rmse=rmse * ureg.N,
            curve_rmse_relative=norm_rmse,
            target_displacement=self.target_displacement,
            target_load=self.target_load,
            simulated_displacement=deflection_history.to('mm').magnitude,
            simulated_load=force_history.to('N').magnitude + pretension_offset,
        )
