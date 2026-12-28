import pytest

from springcalc import CompressionSpring, Material, ParallelSprings, SeriesSprings


def make_spring(free_length=100):
    spring = CompressionSpring(Material(material_name="SL"), 2.5)
    spring.set_geometry(outer_diameter=30, nr_coils=8, free_length=free_length)
    return spring


@pytest.mark.parametrize("assembly", [SeriesSprings, ParallelSprings])
def test_remove_undoes_add(assembly):
    system = assembly(springs=[make_spring(), make_spring(80)])
    before = system.current_system_force(70)[0].magnitude
    extra = make_spring(90)
    system.add(extra)
    assert system.current_system_force(70)[0].magnitude != pytest.approx(before)
    system.remove(extra)
    assert system.current_system_force(70)[0].magnitude == pytest.approx(before)


def test_remove_takes_out_that_object_and_not_an_identical_one():
    first, second = make_spring(), make_spring()
    system = SeriesSprings(springs=[first, second])
    system.remove(second)
    assert len(system.springs) == 1
    assert system.springs[0] is first


def test_remove_rejects_unknown_and_last_spring():
    spring = make_spring()
    system = SeriesSprings(springs=[spring])
    with pytest.raises(ValueError, match="not a direct member"):
        system.remove(make_spring())
    with pytest.raises(ValueError, match="last spring"):
        system.remove(spring)
    assert len(system.springs) == 1


def test_remove_only_reaches_direct_members():
    a, b, c = make_spring(), make_spring(80), make_spring(90)
    pair = ParallelSprings(springs=[a, b])
    system = SeriesSprings(springs=[pair, c])
    with pytest.raises(ValueError, match="not a direct member"):
        system.remove(a)
    pair.remove(a)
    assert system.free_length.to("mm").magnitude == pytest.approx(170)
    system.remove(pair)
    assert system.free_length.to("mm").magnitude == pytest.approx(90)
