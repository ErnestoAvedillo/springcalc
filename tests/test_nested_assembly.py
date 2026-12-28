from pathlib import Path

import numpy as np
import pytest

from springcalc import (CompressionSpring, Material, ParallelSprings, SeriesSprings,
                        fit_assembly_to_curve)

DATA2_CSV = Path(__file__).parent / "data2.csv"


def make_spring(wire_diameter, outer_diameter, free_length):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=outer_diameter, nr_coils=8, free_length=free_length)
    return spring


@pytest.fixture
def springs():
    return make_spring(2.5, 30, 100), make_spring(2, 20, 80), make_spring(3, 30, 100)


def mm(value):
    return value.to("mm").magnitude


def newton(value):
    return value.to("N").magnitude


def rate(spring):
    return spring.spring_constant.to("N/mm").magnitude


def spring_length(spring, force):
    """Length of a single spring, calculated without the library's curves."""
    return max(mm(spring.free_length) - force / rate(spring), mm(spring.solid_length))


def spring_force(spring, length):
    """Force of a single spring, calculated without the library's curves."""
    return max(mm(spring.free_length) - length, 0) * rate(spring)


@pytest.mark.parametrize("length", [200, 190, 175, 150, 130, 80, 60, 46, 44])
def test_parallel_pair_in_series(springs, length):
    a, b, c = springs
    pair = ParallelSprings(springs=[a, b])
    system = SeriesSprings(springs=[pair, c])

    force, lengths = system.current_system_force(length)
    force_c = min(newton(force), spring_force(c, mm(c.solid_length)))
    length_pair, length_c = (mm(value) for value in lengths)
    assert length_pair + length_c == pytest.approx(length)
    assert length_c == pytest.approx(spring_length(c, force_c))
    assert spring_force(a, length_pair) + spring_force(b, length_pair) == pytest.approx(
        newton(force), abs=1e-6)
    # The pair can be asked how it shares the load
    assert sum(newton(f) for f in pair.spring_forces(lengths[0])) == pytest.approx(
        newton(force), abs=1e-6)
    assert mm(system.current_spring_length(force)[0]) == pytest.approx(length)


@pytest.mark.parametrize("length", [180, 150, 120, 100, 70, 36])
def test_series_pair_in_parallel(springs, length):
    a, b, c = springs
    system = ParallelSprings(springs=[SeriesSprings(springs=[a, b]), c])
    force, _ = system.current_system_force(length)
    force_pair, force_c = (newton(f) for f in system.spring_forces(length))
    assert newton(force) == pytest.approx(force_pair + force_c)
    assert force_c == pytest.approx(spring_force(c, length))
    assert spring_length(a, force_pair) + spring_length(b, force_pair) == pytest.approx(length)
    assert mm(system.current_spring_length(force)[0]) == pytest.approx(length)


def test_equivalent_values(springs):
    a, b, c = springs
    system = SeriesSprings(springs=[ParallelSprings(springs=[a, b]), c])
    assert rate(system) == pytest.approx(1 / (1 / (rate(a) + rate(b)) + 1 / rate(c)))
    assert mm(system.free_length) == pytest.approx(200)
    assert mm(system.solid_length) == pytest.approx(44)


def test_nesting_does_not_change_equal_groups(springs):
    a, b, c = springs
    for assembly, length in ((SeriesSprings, 100), (ParallelSprings, 50)):
        flat = assembly(springs=[a, b, c])
        nested = assembly(springs=[assembly(springs=[a, b]), c])
        assert newton(nested.current_system_force(length)[0]) == pytest.approx(
            newton(flat.current_system_force(length)[0]))


def test_add_assembly_and_reject_cycles(springs):
    a, b, c = springs
    pair = ParallelSprings(springs=[a, b])
    system = SeriesSprings(springs=[c])
    system.add(pair)
    assert mm(system.free_length) == pytest.approx(200)
    for outer, inner in ((system, system), (pair, system)):
        with pytest.raises(ValueError, match="contain itself"):
            outer.add(inner)
    assert len(system.springs) == len(pair.springs) == 2


def test_changes_in_nested_assembly_are_seen(springs):
    a, b, c = springs
    pair = ParallelSprings(springs=[a])
    system = SeriesSprings(springs=[pair, c])
    before = newton(system.current_system_force(120)[0])
    pair.add(b)
    assert newton(system.current_system_force(120)[0]) > before


def fit_data2(springs):
    a, b, c = springs
    system = SeriesSprings(springs=[ParallelSprings(springs=[a, b]), c], required_safety_factor=1.5)
    return fit_assembly_to_curve(system, DATA2_CSV)


def test_nested_assembly_follows_data2(springs):
    fit = fit_data2(springs)
    assert fit.curve_rmse_relative < 0.03
    assert min(fit.safety_factors) >= 1.5

    # Compare with the CSV through the public methods of the fitted assembly
    displacement, target = np.loadtxt(DATA2_CSV, delimiter=",", skiprows=1, unpack=True)
    unloaded = mm(fit.assembly.free_length) - mm(fit.initial_travel)
    forces = [newton(fit.assembly.current_system_force(float(unloaded - x))[0]) for x in displacement]
    assert np.sqrt(np.mean((np.array(forces) - target)**2)) < 0.03 * target.max()


if __name__ == "__main__":
    # Show the fitted springs and the graph:  python tests/test_nested_assembly.py
    result = fit_data2((make_spring(2.5, 30, 100), make_spring(2, 20, 80), make_spring(3, 30, 100)))
    fitted_pair, fitted_c = result.assembly.springs
    for name, spring, factor in zip("ABC", (*fitted_pair.springs, fitted_c), result.safety_factors):
        print(f"{name}: wire {mm(spring.wire_diameter):.2f} mm, mean diameter {mm(spring.mean_diameter):.1f} mm, "
              f"{spring.nr_coils:.1f} coils, free length {mm(spring.free_length):.1f} mm, "
              f"{rate(spring):.2f} N/mm, safety factor {factor:.2f}")
    print(f"Error: {result.curve_rmse_relative:.1%}, initial travel: {mm(result.initial_travel):.2f} mm")
    result.get_curve_graph(show=True)
