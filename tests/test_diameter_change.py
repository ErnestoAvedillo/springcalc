from math import pi, sqrt

import pytest

from springcalc import CompressionSpring, Material
from springcalc.inverse_calc.conical_comp_inv import linear_profile
from springcalc.lineal.extension import ExtensionSpring
from springcalc.lineal.generic_compression import CompressionSpringGeneral
from springcalc.pymodels.units import ureg


def outer(spring, length):
    return spring.calculate_outer_diameter_at_position(length * ureg.mm).to("mm").magnitude


@pytest.fixture
def spring():
    spring = CompressionSpring(Material(material_name="DH"), 3)
    spring.set_geometry(outer_diameter=30, nr_coils=8, free_length=80)
    return spring


def test_growth_at_solid_follows_en_13906(spring):
    # Closed and ground ends, the default: 6.5 of the 8 coils are active
    assert spring.nr_active_coils == 6.5
    m = (80 - 3) / 6.5
    expected = 0.1 * (m**2 - 0.8 * m * 3 - 0.2 * 3**2) / 27
    assert outer(spring, 24) - 30 == pytest.approx(expected, rel=1e-9)
    assert expected == pytest.approx(0.4078, abs=1e-4)


def test_growth_starts_at_zero_and_increases(spring):
    values = [outer(spring, length) for length in (80, 70, 50, 30, 24)]
    assert values[0] == pytest.approx(30)
    assert values == sorted(values)


def test_growth_covers_the_geometry_of_a_helix(spring):
    # With ends that cannot turn, the wire length alone gives the diameter.
    # Free ends, as in the standard, let the coil grow more.
    free, solid = (80 - 3) / 6.5, 3
    fixed_ends = sqrt(27**2 + (free**2 - solid**2) / pi**2) + 3
    assert fixed_ends < outer(spring, 24) < fixed_ends + 0.3


def test_conical_spring_uses_its_largest_and_smallest_coils():
    spring = CompressionSpringGeneral(material=Material(material_name="DH"), wire_diameter=3 * ureg.mm)
    spring.set_geometry(f_mean_diameter=linear_profile(40, 25, 80), f_pitch=linear_profile(10, 10, 80),
                        free_length=80 * ureg.mm)
    spring.calculate_spring_properties(num_points=60)
    assert outer(spring, 80) == pytest.approx(43)
    assert 43 < outer(spring, 50) < 43.5
    inner = spring.calculate_inner_diameter_at_position(80 * ureg.mm).to("mm").magnitude
    assert inner == pytest.approx(22)


def test_extension_spring_keeps_its_wire_length():
    spring = ExtensionSpring(Material(material_name="DH"), 1.5)
    spring.set_geometry(outer_diameter=15, nr_coils=20, pitch=1.5, free_length=50)
    assert outer(spring, 50) == pytest.approx(15)
    mean = outer(spring, 100) - 1.5
    pitch = 1.5 + 50 / float(spring.nr_active_coils)
    assert sqrt((pi * mean)**2 + pitch**2) == pytest.approx(sqrt((pi * 13.5)**2 + 1.5**2))
    assert 14.8 < mean + 1.5 < 15
