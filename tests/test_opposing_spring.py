import pytest

from springcalc import CompressionSpring, Material, OpposingSprings, ParallelSprings, ureg


def make_spring(wire_diameter=2.5, outer_diameter=30, free_length=100):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=outer_diameter, nr_coils=8, free_length=free_length)
    return spring


def mm(value):
    return value.to("mm").magnitude


def newton(value):
    return value.to("N").magnitude


def rate(spring):
    return spring.spring_constant.to("N/mm").magnitude


@pytest.fixture
def system():
    # Free 100 and 80 mm, solid 20 and 16 mm, in a space of 130 mm
    return OpposingSprings(left=make_spring(), right=make_spring(2, 20, 80),
                           total_length=140, part_thickness=10)


def test_equal_springs_rest_in_the_middle():
    system = OpposingSprings(left=make_spring(), right=make_spring(), total_length=150)
    assert mm(system.equilibrium_position) == pytest.approx(75)
    assert newton(system.equilibrium_force) == pytest.approx(25 * rate(system.left))


def test_equilibrium(system):
    k_left, k_right = rate(system.left), rate(system.right)
    # 50 mm of compression are shared as two springs in series
    force = 50 / (1 / k_left + 1 / k_right)
    assert newton(system.equilibrium_force) == pytest.approx(force)
    assert mm(system.equilibrium_position) == pytest.approx(100 - force / k_left)
    assert newton(system.net_force(system.equilibrium_position)) == pytest.approx(0, abs=1e-6)


def test_forces_subtract_and_constants_add(system):
    k_left, k_right = rate(system.left), rate(system.right)
    left, right = system.spring_forces(60)
    assert newton(left) == pytest.approx(40 * k_left)
    assert newton(right) == pytest.approx(10 * k_right)
    assert newton(system.net_force(60)) == pytest.approx(40 * k_left - 10 * k_right)
    slope = newton(system.net_force(61)) - newton(system.net_force(60))
    assert slope == pytest.approx(-(k_left + k_right))
    assert rate(system) == pytest.approx(k_left + k_right)


def test_springs_lose_contact(system):
    # The right spring is free below 50 mm, the left one above 100 mm
    assert newton(system.spring_forces(40)[1]) == 0
    assert [mm(length) for length in system.spring_lengths(40)] == pytest.approx([40, 80])
    assert newton(system.spring_forces(110)[0]) == 0
    assert [mm(length) for length in system.spring_lengths(110)] == pytest.approx([100, 20])


@pytest.mark.parametrize("position", [20, 35, 50, 70, 100, 110, 114])
def test_position_and_external_force_are_inverse(system, position):
    external = -system.net_force(position)
    assert mm(system.position_at_force(external)) == pytest.approx(position)


def test_external_force_direction_and_limits(system):
    rest = mm(system.equilibrium_position)
    assert mm(system.position_at_force(50)) > rest > mm(system.position_at_force(-50))
    assert [mm(limit) for limit in system.position_range] == pytest.approx([20, 114])
    assert mm(system.position_at_force(1e6)) == pytest.approx(114)
    assert mm(system.position_at_force(-1e6)) == pytest.approx(20)
    for position in (19, 115):
        with pytest.raises(ValueError, match="between"):
            system.net_force(position)


def test_invalid_spaces():
    springs = {"left": make_spring(), "right": make_spring()}
    with pytest.raises(ValueError, match="do not fit"):
        OpposingSprings(**springs, total_length=39)
    with pytest.raises(ValueError, match="loose"):
        OpposingSprings(**springs, total_length=201)
    for length in (-1, 5 * ureg.N, None):
        with pytest.raises(ValueError):
            OpposingSprings(**springs, total_length=length)
    # Both limits are valid
    assert newton(OpposingSprings(**springs, total_length=200).equilibrium_force) == pytest.approx(0)
    assert mm(OpposingSprings(**springs, total_length=40).equilibrium_position) == pytest.approx(20)


def test_undefined_spring_is_rejected():
    undefined = CompressionSpring(Material(material_name="SL"), 2.5)
    with pytest.raises(ValueError, match="geometry"):
        OpposingSprings(left=undefined, right=make_spring(), total_length=100)


def test_side_can_be_an_assembly():
    pair = ParallelSprings(springs=[make_spring(), make_spring()])
    system = OpposingSprings(left=pair, right=make_spring(), total_length=140)
    # 60 mm of compression: the pair is twice as stiff, so it takes 20 mm
    assert mm(system.equilibrium_position) == pytest.approx(80)
    pair.remove(pair.springs[1])
    assert mm(system.equilibrium_position) == pytest.approx(70)
