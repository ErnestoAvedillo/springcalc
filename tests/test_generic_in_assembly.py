"""CompressionSpringGeneral as a member of the assemblies."""
from pathlib import Path

import pytest

from springcalc import (AssemblyPDFReport, CompressionSpring, CompressionSpringGeneral, Material,
                        OpposingSprings, ParallelSprings, SeriesSprings, fit_assembly_to_curve, ureg)

DATA_CSV = Path(__file__).parent / "data.csv"


def make_cone(preload=0.0, calculate=True):
    """From 40 to 20 mm of mean diameter; it gets stiffer from about 50 mm."""
    spring = CompressionSpringGeneral(Material(material_name="SL"), 3)
    spring.set_geometry(f_mean_diameter=lambda h: 40 * ureg.mm - 0.25 * h,
                        f_pitch=lambda h: 10 * ureg.mm, free_length=80 * ureg.mm)
    if calculate:
        spring.calculate_spring_properties()
    spring.initial_force = preload * ureg.N
    return spring


def make_spring(free_length=100):
    spring = CompressionSpring(Material(material_name="SL"), 2.5)
    spring.set_geometry(outer_diameter=60, nr_coils=8, free_length=free_length)
    return spring


def load(spring, length):
    return spring.calculate_load_at_position(length * ureg.mm).to("N").magnitude


@pytest.mark.parametrize("assembly", [SeriesSprings, ParallelSprings])
def test_alone_follows_its_own_curve(assembly):
    cone = make_cone()
    system = assembly(springs=[cone])
    assert system.springs[0] is cone
    for length in (75, 50, 35, 24):
        assert system.current_system_force(length)[0].magnitude == pytest.approx(load(cone, length), rel=1e-3)
    # Much more than with a constant stiffness
    linear = cone.spring_constant.to("N/mm").magnitude * (80 - 24)
    assert system.current_system_force(24)[0].magnitude > 2 * linear


def test_parallel_adds_the_forces():
    cone, spring = make_cone(), make_spring()
    system = ParallelSprings(springs=[spring])
    system.add(cone)
    assert system.current_system_force(90)[0].magnitude == pytest.approx(load(spring, 90))  # cone not reached
    force, _ = system.current_system_force(35)
    assert force.magnitude == pytest.approx(load(spring, 35) + load(cone, 35), rel=1e-3)
    assert [f.magnitude for f in system.spring_forces(35)] == pytest.approx(
        [load(spring, 35), load(cone, 35)], rel=1e-3)


def test_series_shares_the_force():
    cone, spring = make_cone(), make_spring(200)
    system = SeriesSprings(springs=[cone, spring])
    total, (cone_length, spring_length) = system.current_spring_length(50)
    assert total.magnitude == pytest.approx((cone_length + spring_length).magnitude)
    assert load(cone, cone_length.magnitude) == pytest.approx(50, rel=1e-3)
    assert load(spring, spring_length.magnitude) == pytest.approx(50)
    assert system.current_system_force(total)[0].magnitude == pytest.approx(50)


def test_preload():
    cone, spring = make_cone(preload=30), make_spring()
    series = SeriesSprings(springs=[cone, spring])
    assert series.current_spring_length(20)[1][0].magnitude == pytest.approx(80, abs=1e-5)  # does not move yet
    assert load(cone, series.current_spring_length(50)[1][0].magnitude) == pytest.approx(50, rel=1e-3)

    parallel = ParallelSprings(springs=[cone, spring])
    assert parallel.spring_forces(90)[0].magnitude == 0  # not reached, so no force on the plate
    assert parallel.spring_forces(79.99)[0].magnitude == pytest.approx(30, rel=1e-2)


@pytest.mark.parametrize("preload", [0, 30])
def test_safety_factor_matches_the_spring_alone(preload):
    cone = make_cone(preload)
    factor = ParallelSprings(springs=[cone]).safety_factors(80, 50)[0]
    alone = make_cone(preload)
    for length in (80, 50):
        alone.add_load_position(length * ureg.mm)
    assert factor == pytest.approx(alone.create_goodman_diagram()["analysis"]["safety_factor"], rel=1e-3)


def test_nested_and_opposing():
    cone = make_cone()
    pair = ParallelSprings(springs=[cone, make_spring()])
    system = SeriesSprings(springs=[pair, make_spring()])
    total, lengths = system.current_spring_length(40)
    assert sum(f.magnitude for f in pair.spring_forces(lengths[0])) == pytest.approx(40, rel=1e-3)

    valve = OpposingSprings(left=pair, right=make_spring(), total_length=150)
    left, right = valve.spring_forces(valve.equilibrium_position)
    assert left.magnitude == pytest.approx(right.magnitude, rel=1e-3)


@pytest.mark.parametrize("preload", [0, 10])
def test_directly_in_opposing(preload, tmp_path):
    cone, spring = make_cone(preload), make_spring()
    valve = OpposingSprings(left=cone, right=spring, total_length=130, part_thickness=5)
    assert valve.left is cone
    left, right = valve.spring_forces(45)
    assert left.magnitude == pytest.approx(load(cone, 45), rel=1e-3)
    assert right.magnitude == pytest.approx(load(spring, 80))
    assert valve.net_force(45).magnitude == pytest.approx((left - right).magnitude)
    rest = valve.equilibrium_position
    assert valve.net_force(rest).magnitude == pytest.approx(0, abs=1e-6)
    assert valve.position_at_force(-valve.net_force(45)).magnitude == pytest.approx(45)

    # The same as inside an assembly, and on the other side
    wrapped = OpposingSprings(left=SeriesSprings(springs=[cone]), right=spring, total_length=130, part_thickness=5)
    mirrored = OpposingSprings(left=spring, right=cone, total_length=130, part_thickness=5)
    assert valve.safety_factors(60, 45) == pytest.approx(wrapped.safety_factors(60, 45))
    assert mirrored.equilibrium_position.magnitude == pytest.approx(125 - rest.magnitude)

    path = str(tmp_path / "report.pdf")
    AssemblyPDFReport(valve, positions=[60, 45]).build(path)
    assert Path(path).read_bytes()[:5] == b"%PDF-"

    with pytest.raises(ValueError, match="CompressionSpringGeneral"):
        fit_assembly_to_curve(valve, DATA_CSV)


def test_geometry_must_be_calculated():
    with pytest.raises(ValueError, match="calculate_spring_properties"):
        SeriesSprings(springs=[make_cone(calculate=False)])


def test_curve_fit_is_refused():
    with pytest.raises(ValueError, match="CompressionSpringGeneral"):
        fit_assembly_to_curve(ParallelSprings(springs=[make_cone(), make_spring()]), DATA_CSV)


def test_report(tmp_path):
    cone = make_cone(preload=30)
    system = ParallelSprings(springs=[cone, make_spring()])
    report = AssemblyPDFReport(system, positions=[90, 60, 40])
    copy = report._spring_at_work(cone, report.loads[:, 0])
    lengths = sorted(pc.position.to("mm").magnitude for pc in copy.positions.positions)
    assert lengths == pytest.approx([40, 60, 80], abs=1e-4)
    assert cone.positions.positions == []
    path = str(tmp_path / "report.pdf")
    report.build(path)
    assert Path(path).read_bytes()[:5] == b"%PDF-"
