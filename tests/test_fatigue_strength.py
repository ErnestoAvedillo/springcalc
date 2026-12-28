"""Fatigue strengths against the worked examples of Shigley (9th ed.) and the
diagrams of DIN EN 13906."""
import pytest

from springcalc import CompressionSpring, CompressionSpringGeneral, ExtensionSpring, Material, TorsionSpring
from springcalc.lineal.fatigue_curves import _curves, _groups, get_din_envelope
from springcalc.lineal.goodman import GoodmanAnalyzer, GoodmanData
from springcalc.pymodels.material import get_available_materials
from springcalc.pymodels.units import ureg
from springcalc.pymodels.wire_characteristics import has_RMa_table

KPSI = 6.894757


def analyzer(material="DH", diameter=2.0, load="torsion", cycles=1e7, peened=False):
    data = GoodmanData(material=Material(material_name=material), wire_diameter=diameter,
                       load_type=load, number_cycles=cycles)
    return GoodmanAnalyzer(data, shot_peening=peened)


# --- DIN EN 13906 ---

@pytest.mark.parametrize("diameter, peened, cycles, expected", [
    (1, False, 1e7, 500), (2, False, 1e7, 458), (5, False, 1e7, 395), (10, False, 1e7, 325),  # Bild 17
    (2, True, 1e6, 655), (8, True, 1e6, 525),   # Bild 14
    (2, True, 1e7, 550),                        # Bild 16
])
def test_allowable_stress_from_zero_is_the_one_of_din(diameter, peened, cycles, expected):
    a = analyzer(diameter=diameter, peened=peened, cycles=cycles)
    assert 1000 * a.calculate_safety_factor(1000, 0) == pytest.approx(expected)
    assert a.get_analysis_summary(100, 0)["method"] == "DIN EN 13906"


def test_preloaded_cycle_follows_the_din_line():
    # Bild 17, d = 2 mm: 458 MPa from zero, 995 MPa from 730 MPa
    slope = (995 - 458) / 730
    assert analyzer().calculate_safety_factor(600, 100) == pytest.approx(458 / (600 - slope * 100))


def test_torsion_spring_example_10_8_with_din():
    a = analyzer(diameter=1.829, load="flexion")
    assert a.calculate_safety_factor(1049, 209.8) == pytest.approx(0.78, abs=0.01)


@pytest.mark.parametrize("diameter", [1.5, 2, 4])
def test_din_agrees_with_the_spring_workbook(diameter):
    """docs/Spring calculation all types.xlsm, DH shot peened, 1e6 cycles."""
    a = analyzer(diameter=diameter, peened=True, cycles=1e6)
    workbook = (-5.966634343598435e-9 * 1e6 + 0.3255765303356476) * a.Sut
    assert 1000 * a.calculate_safety_factor(1000, 0) == pytest.approx(workbook, rel=0.07)


def test_every_curve_is_consistent():
    curves = _curves()
    assert (curves["upper_at_zero"] < curves["upper_max"]).all()
    assert (curves["knee_lower"] < curves["upper_max"]).all()
    slopes = (curves["upper_max"] - curves["upper_at_zero"]) / curves["knee_lower"]
    assert slopes.between(0.6, 0.9).all()
    assert set(_groups()["curve_group"]) - {""} == set(curves["group"])


def test_strength_falls_with_life_and_diameter():
    for changes in ([dict(cycles=n) for n in (1e5, 1e6, 3e6, 1e7, 1e8)],
                    [dict(diameter=d) for d in (0.5, 1, 2.5, 7, 10, 10.1, 14)]):
        factors = [analyzer(peened=True, **c).calculate_safety_factor(400, 50) for c in changes]
        assert factors == sorted(factors, reverse=True)


def test_out_of_the_diagrams_the_lower_strength_is_used():
    thick = analyzer(diameter=12)
    assert {e.method for e in thick.envelopes} == {"DIN EN 13906", "Shigley"}
    assert thick.calculate_safety_factor(400, 0) == min(e.safety_factor(400, 0) for e in thick.envelopes)


@pytest.mark.parametrize("material, load, peened", [
    ("SL", "torsion", False), ("SH", "torsion", False), ("DH", "axial", False),
    ("DH", "flexion", True), ("FDSiCr", "torsion", True), ("X5CrNi18-10", "torsion", False)])
def test_shigley_is_used_without_a_din_diagram(material, load, peened):
    a = analyzer(material, load=load, peened=peened)
    assert a.get_analysis_summary(300, 0)["method"] == "Shigley"


# --- Shigley ---

def test_shigley_torsion_factors():
    a = analyzer("SM", diameter=2)  # Sut = 1760 MPa
    k_a = 4.51 * 1760 ** -0.265
    assert a.Sse == pytest.approx(k_a * 0.59 * 700)
    amplitude, mean = 200, 250
    assert a.calculate_safety_factor(450, 50) == pytest.approx(1 / (amplitude / a.Sse + mean / (0.67 * 1760)))


def test_shigley_is_on_the_safe_side_of_example_10_4():
    a = analyzer("SM", diameter=0.092 * 25.4)
    a.wire_char.__dict__["RMa_min"] = 284.1 * KPSI
    a._calculate_factors()
    factor = a.calculate_safety_factor((39.6 + 29.7) * KPSI, (39.6 - 29.7) * KPSI)
    assert factor == pytest.approx(0.97, abs=0.01)  # the book gets 1.23 with the Zimmerli data


def test_shigley_shot_peening_gain():
    assert analyzer("SM", peened=True).Sse == pytest.approx(1.2 * analyzer("SM").Sse)


def test_shigley_bending_uses_tensile_strengths():
    a = analyzer("SM", load="flexion")
    assert a.ultimate == a.Sut
    assert a.yield_strength == pytest.approx(0.78 * a.Sut)


def test_shigley_shear_strength_never_exceeds_the_ultimate():
    strengths = [analyzer("SM", cycles=n).Ssf for n in (1, 1e2, 1e3, 1e4, 1e5, 1e6)]
    assert strengths == sorted(strengths, reverse=True)
    assert strengths[0] == pytest.approx(0.67 * 1760)


@pytest.mark.parametrize("material, factor", [("SM", 0.45), ("FDC", 0.50), ("X5CrNi18-10", 0.35)])
def test_shear_yield_depends_on_the_wire(material, factor):
    a = analyzer(material)
    assert a.Ssy == pytest.approx(factor * a.Sut)


# --- Cycles ---

@pytest.mark.parametrize("material", ["SM", "DH"])
def test_constant_load_is_checked_against_the_stress_limit(material):
    a = analyzer(material)
    stress = 0.6 * a.Sut
    assert a.calculate_safety_factor(stress, stress) < 1
    assert a.calculate_safety_factor(stress, stress) == pytest.approx(a.calculate_safety_factor(stress, stress - 1e-6))


def test_the_sign_of_the_cycle_has_no_effect():
    a = analyzer()
    assert a.calculate_safety_factor(0, -400) == a.calculate_safety_factor(400, 0)
    assert a.calculate_safety_factor(100, -400) == a.calculate_safety_factor(400, -100)
    assert a.calculate_safety_factor(0, 0) == float("inf")


@pytest.mark.parametrize("material", ["SM", "DH"])
@pytest.mark.parametrize("cycle", [(600, 100), (400, -100), (300, 300), (1200, 1100), (0, 0)])
def test_the_diagram_agrees_with_the_factor(material, cycle):
    a = analyzer(material)
    figure = a.plot_diagram(*cycle, show_plot=False)
    line = figure.axes[0].lines[0]
    factor = a.calculate_safety_factor(*cycle)
    inside = cycle[0] <= a.governing_envelope(*cycle).allowed_upper(cycle[1])
    assert inside == (factor >= 1)
    assert max(line.get_ydata()) == pytest.approx(a.governing_envelope(*cycle).upper_max)


# --- Springs ---

def compression(*lengths):
    spring = CompressionSpring(Material(material_name="DH"), 2.5)
    spring.set_geometry(mean_diameter=30, nr_coils=7.5, free_length=59)
    for length in lengths:
        spring.add_load_position(length * ureg.mm)
    return spring.create_goodman_diagram()["analysis"]


def test_a_single_position_works_from_no_load():
    single, cycle = compression(27), compression(59, 27)
    assert single["safety_factor"] == pytest.approx(cycle["safety_factor"])
    assert "Only one load position" in single["warnings"][0]
    assert cycle["warnings"] == []


def test_extension_spring_warns_about_the_hooks():
    spring = ExtensionSpring(Material(material_name="DH"), 2)
    spring.set_mean_diameter(20)
    spring.set_nr_coils(nr_coils=10, pitch=2)
    spring.calculate_wahl_factor()
    spring.add_load_position(25)
    spring.add_load_position(35)
    assert any("hooks" in w for w in spring.create_goodman_diagram()["analysis"]["warnings"])


def test_cone_stress_does_not_depend_on_which_end_is_up():
    stresses = []
    for profile in (lambda h: 30 * ureg.mm - 0.25 * h, lambda h: 15 * ureg.mm + 0.25 * h):
        spring = CompressionSpringGeneral(Material(material_name="DH"), 2.0)
        spring.set_geometry(profile, lambda h: 8 * ureg.mm, 60 * ureg.mm)
        spring.position_length = 40 * ureg.mm
        stresses.append(spring.calculate_stress_at_position(20 * ureg.N).to("MPa").magnitude)
    assert stresses == pytest.approx([209.05, 209.05], rel=1e-3)


def test_torsion_position_by_torque_equals_the_one_by_angle():
    def spring():
        s = TorsionSpring(Material(material_name="DH"), 2.0)
        s.set_geometry(mean_diameter=20, nr_coils=5, pitch=2.1, free_angle=180,
                       fixed_leg_radius=20, mobile_leg_radius=20)
        return s
    by_angle = spring().add_position(angle_travel=40).positions[-1]
    for torque in (by_angle.load, by_angle.load.magnitude):
        by_torque = spring().add_position(torque=torque).positions[-1]
        for name in ("travel", "load", "stress", "outer_diameter"):
            assert getattr(by_torque, name).magnitude == pytest.approx(getattr(by_angle, name).magnitude)


# --- Materials ---

def test_every_material_has_a_strength_table_and_a_wire_type():
    for name in get_available_materials():
        assert has_RMa_table(Material(material_name=name)), name
        assert name in _groups().index


def test_misspelled_names_of_earlier_versions_still_load():
    assert Material(material_name="FDCr").material_name == "FDCrV"
    assert Material(material_name="VFDSiCr").material_name == "FDSiCr"
    assert not {"FDCr", "VFDSiCr"} & set(get_available_materials())


def test_unknown_strength_is_reported():
    material = Material(material_name="DH")
    material.RMa_file = "missing.csv"
    with pytest.warns(UserWarning, match="no strength table"):
        a = GoodmanAnalyzer(GoodmanData(material=material, wire_diameter=2, load_type="torsion"))
    assert "no strength table" in a.warnings[0]


def test_no_envelope_for_a_material_of_the_user():
    assert get_din_envelope("my steel", "shear", False, 2, 1e6) == (None, False)
