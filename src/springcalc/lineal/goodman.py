import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pydantic import BaseModel, computed_field, field_validator
from ..pymodels.wire_characteristics import WireCharacteristics, has_RMa_table
from ..pymodels.material import Material
from springcalc.regresiones.factor_f.usar_modelo_factor_f import ModelFactorF
from math import log10
import io
import base64
from pint import Quantity
from ..pymodels.units import ureg
from .fatigue_curves import FatigueEnvelope, get_din_envelope, get_wire_type
from .plotting import interactive_backend

class GoodmanData(BaseModel):
    """Data model for the Goodman diagram - validation and data only"""
    material: Material
    wire_diameter: float
    load_type: str = "axial"
    number_cycles: int = 1e6  # Number of cycles for fatigue analysis, default 1 million

    @field_validator('wire_diameter', mode='before')
    @classmethod
    def validate_wire_diameter(cls, v):
        if isinstance(v, Quantity):
            return float(v.to('mm').magnitude)
        if isinstance(v, (int, float)):
            return float(v)
        return float(ureg(v).to('mm').magnitude)

    @computed_field
    @property
    def wire_characteristics(self) -> WireCharacteristics:
        """Wire characteristics computed automatically"""
        return WireCharacteristics(material=self.material, wire_diameter=self.wire_diameter)


# Yield strength as a fraction of Sut. Shear: Shigley 9th ed., table 10-6.
# Tension: Eq. (10-57).
SHEAR_YIELD_FACTOR = {"cold_drawn": 0.45, "oil_tempered": 0.50, "austenitic": 0.35}
TENSILE_YIELD_FACTOR = {"cold_drawn": 0.78, "oil_tempered": 0.87, "austenitic": 0.61}
# Shigley, Eq. (6-8): the endurance limit of steel stops growing with Sut
MAX_ENDURANCE_LIMIT = 700.0
# Shigley, section 10-9: peening raises the fatigue strength "20 percent or more"
SHOT_PEENING_GAIN = 1.2


class GoodmanAnalyzer:
    """Fatigue analysis of a spring wire.

    The strength comes from the diagrams of DIN EN 13906 when there is one for
    the material, load, shot peening and life. Otherwise it is estimated with
    the modified Goodman criterion of Shigley. Beyond the thickest wire or the
    longest life of the diagrams, the lower of both strengths is used.
    """

    def __init__(self, data: GoodmanData, shot_peening: bool = False):
        self.data = data
        self.wire_char = data.wire_characteristics
        self.shot_peening = shot_peening
        self.warnings = []
        if not has_RMa_table(data.material):
            self.warnings.append(f"There is no strength table for {data.material.material_name}: "
                                 f"a tensile strength of {self.wire_char.RMa_min:.0f} MPa was assumed.")
        self._calculate_factors()

    def _calculate_factors(self):
        """Calculate the strengths according to Shigley, and the envelopes used"""
        is_shear = self.data.load_type == "torsion"
        cycles = self.data.number_cycles
        wire_type = get_wire_type(self.data.material.material_name)

        # Static strengths. Ssu: Eq. (6-54)
        self.Sut = float(self.wire_char.RMa_min)
        self.Ssu = 0.67 * self.Sut
        self.Ssy = SHEAR_YIELD_FACTOR[wire_type] * self.Sut
        self.Sy = TENSILE_YIELD_FACTOR[wire_type] * self.Sut
        # Strengths against the kind of stress of this load
        self.ultimate = self.Ssu if is_shear else self.Sut
        self.yield_strength = self.Ssy if is_shear else self.Sy

        # Uncorrected endurance limit
        self.Sse_prime = min(float(self.wire_char.material.elastic_limit_factor) * self.Sut, MAX_ENDURANCE_LIMIT)

        # Marin factors, section 6-9
        # surface factor
        self.k_a = min(4.51 * self.Sut**(-0.265), 1.0)
        if self.shot_peening:
            self.k_a = min(self.k_a * SHOT_PEENING_GAIN, 1.0)

        # size factor. Not above 1: the formula gives up to 1.11 for wires
        # between 2.79 and 7.5 mm, stronger than the thinner ones.
        if self.data.load_type in ["torsion", "flexion"]:
            if 2.79 <= self.data.wire_diameter <= 51:
                self.k_b = min(1.24 * (self.data.wire_diameter ** -0.107), 1.0)
            elif self.data.wire_diameter > 51:
                self.k_b = 1.51 * (self.data.wire_diameter ** -0.157)
            else:
                self.k_b = 1.0
        else:
            self.k_b = 1.0

        # load factor, Eq. (6-26)
        self.k_c = {"torsion": 0.59, "axial": 0.85}.get(self.data.load_type, 1.0)
        # temperature factor
        self.k_d = 1.0
        # reliability factor
        self.k_e = 1.0
        self.Sse = self.k_a * self.k_b * self.k_c * self.k_d * self.k_e * self.Sse_prime

        # Strength for the required life, Eqs. (6-13) to (6-17)
        self.factor_f = float(ModelFactorF().predict(self.Sut))
        strength_1e3 = self.factor_f * self.ultimate
        if cycles <= 1e3:
            self.Ssf = self.ultimate * (cycles ** (log10(self.factor_f) / 3))
        elif cycles >= 1e6:
            self.Ssf = self.Sse
        else:
            a = strength_1e3 ** 2 / self.Sse
            b = -log10(strength_1e3 / self.Sse) / 3
            self.Ssf = a * (cycles ** b)

        # The Goodman line amplitude/Ssf + mean/ultimate = 1, written in terms
        # of the upper and lower stresses of the cycle
        shigley = FatigueEnvelope(
            upper_at_zero=2 / (1 / self.Ssf + 1 / self.ultimate),
            slope=(self.ultimate - self.Ssf) / (self.ultimate + self.Ssf),
            upper_max=self.yield_strength,
            method="Shigley",
            source="Shigley 9th ed., modified Goodman",
        )
        din, covered = None, False
        if self.data.load_type in ("torsion", "flexion"):
            din, covered = get_din_envelope(self.data.material.material_name, "shear" if is_shear else "bending",
                                            self.shot_peening, self.data.wire_diameter, cycles)
        if din is None:
            self.envelopes = [shigley]
        else:
            self.envelopes = [din] if covered else [din, shigley]

    @staticmethod
    def _to_mpa_float(value) -> float:
        if isinstance(value, Quantity):
            return float(value.to('MPa').magnitude)
        return float(value)

    def _cycle(self, sigma_max, sigma_min) -> tuple[float, float]:
        """Upper and lower stress in MPa, with the larger one in absolute
        value as a positive upper stress. The sign has no meaning in torsion,
        and in bending the opposite face of the wire sees the opposite sign."""
        upper, lower = self._to_mpa_float(sigma_max), self._to_mpa_float(sigma_min)
        upper, lower = max(upper, lower), min(upper, lower)
        return (upper, lower) if upper >= -lower else (-lower, -upper)

    def governing_envelope(self, sigma_max: float, sigma_min: float) -> FatigueEnvelope:
        """The envelope that gives the lowest safety factor for a cycle"""
        upper, lower = self._cycle(sigma_max, sigma_min)
        if upper <= 0:
            return self.envelopes[0]
        return min(self.envelopes, key=lambda envelope: envelope.safety_factor(upper, lower))

    def plot_diagram(self, sigma_max: float, sigma_min: float, show_plot: bool = True):
        """
        Plot the Goodman diagram with the operating point marked: upper stress
        of the cycle against its lower stress, as in DIN EN 13906

        Args:
            sigma_max: Maximum stress of the load cycle
            sigma_min: Minimum stress of the load cycle
            show_plot: Whether to show the plot immediately

        Returns:
            matplotlib Figure for further flexibility
        """
        upper, lower = self._cycle(sigma_max, sigma_min)
        envelope = self.governing_envelope(sigma_max, sigma_min)
        cap = envelope.upper_max

        with interactive_backend(show_plot):
            fig, ax = plt.subplots(figsize=(10, 8))

            start = min(0.0, 1.2 * lower)
            # Corners of the envelope: the line may already start at the limit
            knee = (cap - envelope.upper_at_zero) / envelope.slope if envelope.slope > 0 else cap
            line_x = [start] + ([knee] if start < knee < cap else []) + [cap]
            line_y = [envelope.allowed_upper(x) for x in line_x]
            ax.plot(line_x, line_y, 'b-', linewidth=2, label='Allowable upper stress')
            ax.fill_between(line_x, line_x, line_y, alpha=0.25, color='lightblue', label='Safe region')
            ax.plot([start, cap], [start, cap], 'k--', linewidth=1, alpha=0.7, label='Constant load')

            # Operating point, and the line along which the load grows
            safety_factor = self.calculate_safety_factor(sigma_max, sigma_min)
            ax.plot([lower, lower], [lower, upper], 'r-', linewidth=2)
            ax.plot(lower, upper, 'ro', markersize=8, label=f'Operating point: {lower:.1f} to {upper:.1f} MPa')
            if upper > 0:
                ax.plot([0, lower * safety_factor], [0, upper * safety_factor], 'g:', linewidth=1.5,
                        label='Load line up to the limit')

            ax.set_title(f'Goodman Diagram - Material: {self.data.material.material_name}')
            ax.set_xlabel('Lower stress of the cycle (MPa)')
            ax.set_ylabel('Upper stress of the cycle (MPa)')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right')

            info = [f"Method: {envelope.method}",
                    envelope.source,
                    f"Nr of cycles: {self.data.number_cycles:.1e}",
                    f"Shot peening: {'yes' if self.shot_peening else 'no'}",
                    f"Upper stress from zero = {envelope.upper_at_zero:.1f} MPa",
                    f"Upper stress limit = {cap:.1f} MPa"]
            if envelope.method == "Shigley":
                info += [f"kₐ = {self.k_a:.3f}, k_b = {self.k_b:.3f}, k_c = {self.k_c:.3f}",
                         f"Se = {self.Sse:.1f} MPa, Sf = {self.Ssf:.1f} MPa"]
            info.append(f"Safety factor: {safety_factor:.2f}")
            ax.text(0.02, 0.98, "\n".join(info), transform=ax.transAxes,
                    verticalalignment='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            if show_plot:
                plt.show()

        return fig

    def get_diagram_image(self, sigma_max: float, sigma_min: float):
        """Return the Goodman diagram image in base64"""
        fig = self.plot_diagram(sigma_max, sigma_min, show_plot=False)
        # Save the diagram as base64
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        goodman_image = base64.b64encode(buffer.getvalue()).decode()
        plt.close(fig)
        return goodman_image

    def calculate_safety_factor(self, sigma_max: float, sigma_min: float) -> float:
        """
        Safety factor of a stress cycle: how much both stresses can grow, in
        proportion, before reaching the fatigue line or the stress limit.

        Args:
            sigma_max: Maximum stress of the cycle
            sigma_min: Minimum stress of the cycle

        Returns:
            Safety factor (inf without load)
        """
        upper, lower = self._cycle(sigma_max, sigma_min)
        if upper <= 0:
            return float('inf')
        return min(envelope.safety_factor(upper, lower) for envelope in self.envelopes)

    def get_analysis_summary(self, sigma_max: float, sigma_min: float) -> dict:
        """
        Return a complete summary of the Goodman analysis

        Returns:
            Dictionary with all calculated parameters. `method` and `source`
            tell where the strength used comes from, and `limits` holds it.
            `factors`, Se and Sf are the ones of Shigley, only used when that
            is the method.
        """
        sigma_max = self._to_mpa_float(sigma_max)
        sigma_min = self._to_mpa_float(sigma_min)
        envelope = self.governing_envelope(sigma_max, sigma_min)

        return {
            'material': self.data.material.material_name,
            'wire_diameter': self.data.wire_diameter,
            'load_type': self.data.load_type,
            'method': envelope.method,
            'source': envelope.source,
            'limits': {
                'upper_at_zero_MPa': envelope.upper_at_zero,
                'slope': envelope.slope,
                'upper_max_MPa': envelope.upper_max
            },
            'factors': {
                'k_a': self.k_a,
                'k_b': self.k_b,
                'k_c': self.k_c,
                'k_d': self.k_d,
                'k_e': self.k_e
            },
            'strengths': {
                'Se_MPa': self.Sse,
                'Sf_MPa': self.Ssf,
                'RMa_min_MPa': self.wire_char.RMa_min,
                'RMa_max_MPa': self.wire_char.RMa_max
            },
            'operation_point': {
                'sigma_max_MPa': sigma_max,
                'sigma_min_MPa': sigma_min,
                'mean_tension_MPa': (sigma_max + sigma_min) / 2,
                'amplitude_MPa': (sigma_max - sigma_min) / 2
            },
            'safety_factor': self.calculate_safety_factor(sigma_max, sigma_min),
            'warnings': list(self.warnings)
        }


def analyze_spring(spring, load_type: str, show: bool = False, notes: tuple = ()):
    """Goodman analysis of a spring from its recorded load positions, shared
    by the `create_goodman_diagram` method of every spring.

    With a single position there is no cycle to analyze, so the spring is
    taken to work between that position and no load.

    Returns the dictionary with the image, analysis and stresses, or None when
    the diagram is only shown.
    """
    positions = spring.positions.positions
    if not positions:
        raise ValueError("No load positions available for Goodman analysis")
    stress_max, stress_min = spring.get_stress_max(), spring.get_stress_min()
    load_max, load_min = spring.get_load_max(), spring.get_load_min()
    notes = list(notes)
    if len(positions) == 1:
        stress_min, load_min = 0 * stress_min, 0 * load_min
        notes.append("Only one load position was given: the spring is taken to work between it and no load.")

    data = GoodmanData(material=spring.material, wire_diameter=spring.wire_diameter,
                       load_type=load_type, number_cycles=int(spring.number_cycles))
    analyzer = GoodmanAnalyzer(data, shot_peening=spring.shot_peening)
    analyzer.warnings += notes
    if show:
        analyzer.plot_diagram(stress_max, stress_min)
        return None
    return {
        'image': analyzer.get_diagram_image(stress_max, stress_min),
        'analysis': analyzer.get_analysis_summary(stress_max, stress_min),
        'stresses': {
            'stress_max': round(stress_max, 2),
            'stress_min': round(stress_min, 2),
            'load_max': round(load_max, 2),
            'load_min': round(load_min, 2)
        }
    }


# Backwards compatibility: keep the original interface so existing code doesn't break
class Goodman(GoodmanAnalyzer):
    """Backwards-compatibility class - uses the new architecture internally"""

    def __init__(self, material: Material, wire_diameter: float, load_type: str = "axial", number_cycles: int = 1e6, shot_peening: bool = False):
        data = GoodmanData(material=material, wire_diameter=wire_diameter, load_type=load_type, number_cycles=number_cycles)
        super().__init__(data, shot_peening=shot_peening)

    def plot_goodman_graph(self, sigma_max: float, sigma_min: float):
        """Original method kept for backwards compatibility"""
        return self.plot_diagram(sigma_max, sigma_min, show_plot=True)

    def get_goodman_graph(self, sigma_max: float, sigma_min: float):
        """Original method kept for backwards compatibility"""
        return self.plot_diagram(sigma_max, sigma_min, show_plot=False)
