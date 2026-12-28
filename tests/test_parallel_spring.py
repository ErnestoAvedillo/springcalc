import pytest

from springcalc import CompressionSpring, Material, ParallelSprings


def make_spring(free_length=100, wire_diameter=2.5, outer_diameter=30):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=outer_diameter, nr_coils=8, free_length=free_length)
    return spring


def mm(value):
    return value.to("mm").magnitude


def newton(value):
    return value.to("N").magnitude


def rate(value):
    return value.to("N/mm").magnitude


def test_two_equal_springs():
    spring = make_spring()
    system = ParallelSprings(springs=[spring, make_spring()])
    assert rate(system.spring_constant) == pytest.approx(2 * rate(spring.spring_constant))
    assert mm(system.free_length) == pytest.approx(100)
    assert mm(system.solid_length) == pytest.approx(20)


def test_short_spring_joins_later():
    long, short = make_spring(100), make_spring(80, 2, 20)
    system = ParallelSprings(springs=[short, long])
    k_long, k_short = rate(long.spring_constant), rate(short.spring_constant)

    force, lengths = system.current_system_force(90)
    assert newton(force) == pytest.approx(10 * k_long)
    assert [mm(length) for length in lengths] == pytest.approx([80, 90])

    force, lengths = system.current_system_force(60)
    assert newton(force) == pytest.approx(40 * k_long + 20 * k_short)
    assert [newton(f) for f in system.spring_forces(60)] == pytest.approx(
        [20 * k_short, 40 * k_long])
    assert [mm(length) for length in lengths] == pytest.approx([60, 60])


@pytest.mark.parametrize("length", [100, 90, 80, 70, 60, 40, 20])
def test_force_and_length_are_inverse(length):
    system = ParallelSprings(springs=[make_spring(80, 2, 20), make_spring(100), make_spring(60)])
    force, _ = system.current_system_force(length)
    total, _ = system.current_spring_length(force)
    assert mm(total) == pytest.approx(length)


def test_spring_shorter_than_solid_length_never_works():
    # 24 mm free, but the other spring is solid at 32 mm
    system = ParallelSprings(springs=[make_spring(100, 4), make_spring(24, 1, 15)])
    force, _ = system.current_system_force(32)
    assert newton(force) == pytest.approx(68 * rate(system.springs[0].spring_constant))
    assert mm(system.current_spring_length(force)[0]) == pytest.approx(32)


def test_force_beyond_solid_keeps_solid_length():
    system = ParallelSprings(springs=[make_spring()])
    assert mm(system.current_spring_length(1e6)[0]) == pytest.approx(20)


def test_add_and_invalid_inputs():
    system = ParallelSprings(springs=[make_spring()])
    system.add(make_spring(120))
    assert mm(system.free_length) == pytest.approx(120)
    with pytest.raises(ValueError):
        system.add(CompressionSpring(Material(material_name="SL"), 2.5))
    with pytest.raises(ValueError):
        ParallelSprings(springs=[])
    for length in (121, 19):
        with pytest.raises(ValueError):
            system.current_system_force(length)
    with pytest.raises(ValueError):
        system.current_spring_length(-1)
