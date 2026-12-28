import numpy as np
import pytest

from springcalc import (CompressionSpring, Material, OpposingSprings, ParallelSprings,
                        SeriesSprings, fit_assembly_to_curve)
from springcalc.lineal.goodman import GoodmanAnalyzer, GoodmanData
from springcalc.pymodels.wire_characteristics import get_standard_wire_diameters


def make_spring(wire_diameter=2.5, outer_diameter=30, nr_coils=8, free_length=100):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=outer_diameter, nr_coils=nr_coils, free_length=free_length)
    return spring


def goodman_factor(spring, force_max, force_min):
    """Safety factor calculated apart from the assembly."""
    data = GoodmanData(material=spring.material, wire_diameter=spring.wire_diameter, load_type="torsion")
    stress = [spring.calculate_stress_at_position(force) for force in (force_max, force_min)]
    return GoodmanAnalyzer(data).calculate_safety_factor(*stress)


def write_curve(path, displacement, load):
    path.write_text("displacement,load\n" + "".join(f"{x},{y}\n" for x, y in zip(displacement, load)))
    return str(path)


def test_safety_factors_of_each_spring():
    a, b, c = make_spring(), make_spring(2, 20, 8, 80), make_spring(3)
    pair = ParallelSprings(springs=[a, b])
    system = SeriesSprings(springs=[pair, c])
    forces = []
    for length in (190, 130):
        force, lengths = system.current_system_force(length)
        forces.append([*pair.spring_forces(lengths[0]), force])
    expected = [goodman_factor(s, high, low) for s, low, high in zip((a, b, c), *forces)]
    assert system.safety_factors(190, 130) == pytest.approx(expected, rel=1e-4)
    assert system.safety_factors(130, 190) == pytest.approx(expected, rel=1e-4)
    assert system.safety_factors(200, 200) == [float("inf")] * 3


def test_safety_factors_of_opposing_springs():
    a, b = make_spring(), make_spring(2, 20, 8, 80)
    system = OpposingSprings(left=a, right=b, total_length=130)
    (a1, b1), (a2, b2) = system.spring_forces(60), system.spring_forces(75)
    assert system.safety_factors(60, 75) == pytest.approx(
        [goodman_factor(a, a1, a2), goodman_factor(b, b2, b1)], rel=1e-4)


def test_required_factor_must_be_positive():
    with pytest.raises(ValueError):
        ParallelSprings(springs=[make_spring()], required_safety_factor=0)


@pytest.mark.parametrize("kind", ["parallel", "series", "opposing"])
def test_fit_meets_the_required_factor(tmp_path, kind):
    a, b = make_spring(nr_coils=10, free_length=110), make_spring(2, 20, 7, 85)
    if kind == "opposing":
        known = OpposingSprings(left=a, right=b, total_length=140)
        displacement = np.linspace(-30, 30, 16)
        rest = known.equilibrium_position.magnitude
        load = [-known.net_force(float(rest + x)).magnitude for x in displacement]
        system = OpposingSprings(left=make_spring(), right=make_spring(2, 20, 8, 80),
                                 total_length=140, required_safety_factor=1.5)
    else:
        assembly = SeriesSprings if kind == "series" else ParallelSprings
        known = assembly(springs=[a, b])
        displacement = np.linspace(0, 75, 16)
        free = known.free_length.magnitude
        load = [known.current_system_force(float(free - x))[0].magnitude for x in displacement]
        system = assembly(springs=[make_spring(), make_spring(2, 20, 8, 80)], required_safety_factor=1.5)

    fit = fit_assembly_to_curve(system, write_curve(tmp_path / "curve.csv", displacement, load))
    assert fit.curve_rmse_relative < 1e-2
    assert min(fit.safety_factors) >= 1.5
    assert fit.assembly.required_safety_factor == 1.5

    # Check the result through the public methods of the fitted assembly
    if kind == "opposing":
        springs = [fit.assembly.left, fit.assembly.right]
        rest = fit.assembly.equilibrium_position.magnitude
        factors = fit.assembly.safety_factors(rest - 30, rest + 30)
    else:
        springs = fit.assembly.springs
        free = fit.assembly.free_length.magnitude
        factors = fit.assembly.safety_factors(free, free - 75)
    assert factors == pytest.approx(fit.safety_factors, rel=1e-6)
    for spring in springs:
        assert min(abs(spring.wire_diameter.magnitude - d) for d in get_standard_wire_diameters()) < 1e-9


def test_only_the_assembly_with_a_requirement_changes_wire(tmp_path):
    a, b, c = make_spring(), make_spring(2, 20, 8, 80), make_spring(3)
    pair = ParallelSprings(springs=[a, b], required_safety_factor=1.5)
    system = SeriesSprings(springs=[pair, c])
    csv = write_curve(tmp_path / "curve.csv", [0, 20, 40, 60, 80], [0, 45, 110, 180, 250])
    fit = fit_assembly_to_curve(system, csv)
    assert min(fit.safety_factors[:2]) >= 1.5
    fitted_c = fit.assembly.springs[1]
    assert fitted_c.wire_diameter == c.wire_diameter
    assert fitted_c.mean_diameter == c.mean_diameter
    assert fit.assembly.springs[0].required_safety_factor == 1.5


def test_impossible_factor_is_rejected(tmp_path):
    system = ParallelSprings(springs=[make_spring()], required_safety_factor=50)
    csv = write_curve(tmp_path / "curve.csv", [0, 50], [0, 200])
    with pytest.raises(ValueError, match="No standard wire"):
        fit_assembly_to_curve(system, csv)
