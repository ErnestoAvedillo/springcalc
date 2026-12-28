from pathlib import Path

import numpy as np
import pytest

from springcalc import (CompressionSpring, Material, OpposingSprings, ParallelSprings,
                        SeriesSprings, fit_assembly_to_curve)

DATA_CSV = Path(__file__).parent / "data.csv"


def make_spring(wire_diameter, outer_diameter, nr_coils, free_length):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=outer_diameter, nr_coils=nr_coils, free_length=free_length)
    return spring


def spring_a(nr_coils=8, free_length=100):
    return make_spring(2.5, 30, nr_coils, free_length)


def spring_b(nr_coils=8, free_length=80):
    return make_spring(2, 20, nr_coils, free_length)


def write_curve(path, displacement, load):
    rows = [f"{x},{y}\n" for x, y in zip(displacement, load)]
    path.write_text("displacement,load\n" + "".join(rows))
    return str(path)


def load_at_travel(system, travel):
    if isinstance(system, OpposingSprings):
        position = system.equilibrium_position.to("mm").magnitude + travel
        return -system.net_force(float(position)).to("N").magnitude
    length = system.free_length.to("mm").magnitude - travel
    return system.current_system_force(float(length))[0].to("N").magnitude


def build(kind, a, b):
    if kind == "series":
        return SeriesSprings(springs=[a, b])
    if kind == "parallel":
        return ParallelSprings(springs=[a, b])
    if kind == "nested":
        return SeriesSprings(springs=[ParallelSprings(springs=[a, b]), make_spring(3, 30, 8, 100)])
    return OpposingSprings(left=a, right=b, total_length=140)


@pytest.mark.parametrize("kind, start, end", [("series", 0, 110), ("parallel", 0, 75),
                                              ("nested", 0, 130), ("opposing", -30, 30)])
def test_recovers_the_curve_of_a_known_assembly(tmp_path, kind, start, end):
    known = build(kind, spring_a(10, 70 if kind == "series" else 110), spring_b(7, 85))
    displacement = np.linspace(start, end, 20)
    load = [load_at_travel(known, x) for x in displacement]
    fit = fit_assembly_to_curve(build(kind, spring_a(), spring_b()),
                                write_curve(tmp_path / "curve.csv", displacement, load))
    assert type(fit.assembly) is type(known)
    assert fit.curve_rmse_relative < 1e-3
    # Independent of the simulation made by the fit itself
    assert [load_at_travel(fit.assembly, x) for x in displacement] == pytest.approx(
        load, abs=2e-3 * np.abs(load).max())


def test_only_coils_and_free_length_change(tmp_path):
    original = build("parallel", spring_a(), spring_b())
    known = build("parallel", spring_a(10, 110), spring_b(7, 85))
    displacement = np.linspace(0, 75, 16)
    csv = write_curve(tmp_path / "curve.csv", displacement, [load_at_travel(known, x) for x in displacement])
    fit = fit_assembly_to_curve(original, csv)
    assert [s.nr_coils for s in fit.assembly.springs] == pytest.approx([10, 7], rel=1e-2)
    for before, after in zip(original.springs, fit.assembly.springs):
        assert before.nr_coils == 8
        assert after is not before
        assert after.wire_diameter == before.wire_diameter
        assert after.mean_diameter == before.mean_diameter
        assert after.material.material_name == before.material.material_name


def test_preload_is_fitted(tmp_path):
    known = build("parallel", spring_a(10, 110), spring_b(7, 85))
    displacement = np.linspace(0, 60, 16)
    csv = write_curve(tmp_path / "curve.csv", displacement, [load_at_travel(known, x + 10) for x in displacement])
    fit = fit_assembly_to_curve(build("parallel", spring_a(), spring_b()), csv)
    assert fit.curve_rmse_relative < 1e-3
    assert fit.initial_travel.to("mm").magnitude == pytest.approx(10, abs=0.1)


def test_same_spring_used_twice_stays_the_same(tmp_path):
    spring = spring_a()
    known = ParallelSprings(springs=[spring_a(10, 110)] * 2)
    displacement = np.linspace(0, 60, 10)
    csv = write_curve(tmp_path / "curve.csv", displacement, [load_at_travel(known, x) for x in displacement])
    fit = fit_assembly_to_curve(ParallelSprings(springs=[spring, spring]), csv)
    assert fit.assembly.springs[0].nr_coils == pytest.approx(10, rel=1e-2)
    assert fit.assembly.springs[0].nr_coils == fit.assembly.springs[1].nr_coils


def test_sample_curve_and_graph():
    fit = fit_assembly_to_curve(build("parallel", spring_a(), spring_b()), DATA_CSV)
    assert fit.curve_rmse_relative < 0.1
    assert len(fit.simulated_load) == len(fit.target_load)
    assert fit.get_curve_graph()


def test_unreachable_travel_is_rejected(tmp_path):
    csv = write_curve(tmp_path / "curve.csv", [0, 100], [0, 300])
    with pytest.raises(ValueError, match="solid"):
        fit_assembly_to_curve(ParallelSprings(springs=[spring_a()]), csv, max_free_length=60)


def test_invalid_input(tmp_path):
    system = ParallelSprings(springs=[spring_a()])
    for displacement, load in (([5, 5], [1, 2]), ([0, 1], [0, 0]), ([0, 1], [0, ""])):
        with pytest.raises(ValueError):
            fit_assembly_to_curve(system, write_curve(tmp_path / "curve.csv", displacement, load))
    with pytest.raises(ValueError):
        fit_assembly_to_curve(spring_a(), DATA_CSV)
