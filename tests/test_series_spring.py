import pytest

from springcalc.assembly.series_spring import SeriesSprings
from springcalc.lineal.compresion import CompressionSpring
from springcalc.pymodels.material import Material
from springcalc.pymodels.units import ureg


def make_spring(wire_diameter=2.5):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=30, nr_coils=8, free_length=100)
    return spring


def mm(value):
    return value.to("mm").magnitude


def solid_force(spring):
    return spring.spring_constant * (spring.free_length - spring.solid_length)


def test_two_equal_springs():
    spring = make_spring()
    system = SeriesSprings(springs=[spring, make_spring()])
    assert system.spring_constant.to("N/mm").magnitude == pytest.approx(
        spring.spring_constant.to("N/mm").magnitude / 2)
    assert mm(system.free_length) == pytest.approx(200)
    assert mm(system.solid_length) == pytest.approx(40)


def test_add_updates_system():
    system = SeriesSprings(springs=[make_spring()])
    system.add(make_spring(3))
    assert len(system.springs) == 2
    assert mm(system.free_length) == pytest.approx(200)
    assert mm(system.solid_length) == pytest.approx(44)


def test_invalid_springs_are_rejected():
    undefined = CompressionSpring(Material(material_name="SL"), 2.5)
    with pytest.raises(ValueError):
        SeriesSprings(springs=[])
    with pytest.raises(ValueError):
        SeriesSprings(springs=[undefined])
    system = SeriesSprings(springs=[make_spring()])
    for invalid in (undefined, "spring"):
        with pytest.raises(ValueError):
            system.add(invalid)
    assert len(system.springs) == 1


def test_soft_spring_stops_at_solid_length():
    soft, stiff = make_spring(2.5), make_spring(3)
    system = SeriesSprings(springs=[stiff, soft])
    force = (solid_force(soft) + solid_force(stiff)) / 2
    total, lengths = system.current_spring_length(force)
    assert mm(lengths[1]) == pytest.approx(mm(soft.solid_length))
    assert mm(lengths[0]) == pytest.approx(
        mm(stiff.free_length - force / stiff.spring_constant))
    assert mm(total) == pytest.approx(sum(mm(length) for length in lengths))


@pytest.mark.parametrize("length", [200, 150, 100, 60, 50, 44])
def test_force_and_length_are_inverse(length):
    system = SeriesSprings(springs=[make_spring(3), make_spring(2.5)])
    force, _ = system.current_system_force(length)
    total, _ = system.current_spring_length(force)
    assert mm(total) == pytest.approx(length)


def test_out_of_range_inputs():
    system = SeriesSprings(springs=[make_spring()])
    for length in (101, 19, 19 * ureg.mm):
        with pytest.raises(ValueError):
            system.current_system_force(length)
    with pytest.raises(ValueError):
        system.current_spring_length(-1)
