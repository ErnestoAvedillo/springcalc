from pathlib import Path

import numpy as np
import pytest

from springcalc import (AssemblyPDFReport, CompressionSpring, Material, OpposingSprings,
                        ParallelSprings, SeriesSprings, fit_assembly_to_curve)

DATA_CSV = Path(__file__).parent / "data.csv"


def make_spring(wire_diameter=2.5, outer_diameter=30, free_length=100):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=outer_diameter, nr_coils=8, free_length=free_length)
    return spring


@pytest.fixture
def springs():
    return make_spring(), make_spring(2, 20, 80), make_spring(3)


def nested(springs, **data):
    a, b, c = springs
    return SeriesSprings(springs=[ParallelSprings(springs=[a, b]), c], **data)


def texts(elements):
    """Plain text of all the paragraphs of a report, also the grouped ones."""
    found = []
    for element in elements:
        if hasattr(element, "getPlainText"):
            found.append(element.getPlainText())
        found += texts(getattr(element, "_content", None) or [])
    return found


def test_report_includes_every_spring(springs, tmp_path):
    report = AssemblyPDFReport(nested(springs), positions=[190, 160, 130], names=["Outer", "Inner", "Base"])
    content = texts(report._build_story())
    assert content.count("Spring data") == 3
    assert content.count("Fatigue analysis (Goodman diagram)") == 3
    assert all(name in content for name in ("Outer", "Inner", "Base"))

    path = str(tmp_path / "report.pdf")
    assert report.build(path) == path
    assert Path(path).read_bytes()[:5] == b"%PDF-"


def test_loads_and_safety_factors_match_the_assembly(springs):
    system = nested(springs)
    report = AssemblyPDFReport(system, positions=[130, 190, 160])
    assert list(report.points) == [190, 160, 130]
    forces = [system.current_system_force(x)[0].magnitude for x in (190, 160, 130)]
    assert report.forces == pytest.approx(forces)
    assert report.loads[:, 0] + report.loads[:, 1] == pytest.approx(forces)
    assert report.safety_factors == pytest.approx(system.safety_factors(190, 130))


def test_springs_are_reported_at_their_real_lengths_and_not_modified(springs):
    springs[0].add_load_position(70)
    report = AssemblyPDFReport(nested(springs), positions=[190, 130])
    working = report._spring_at_work(springs[0], report.loads[:, 0])
    assert [p.load.magnitude for p in working.get_data_positions()] == pytest.approx(report.loads[:, 0])
    result = working.create_goodman_diagram()["analysis"]["safety_factor"]
    assert float(result) == pytest.approx(report.safety_factors[0], rel=1e-3)
    assert len(springs[0].get_data_positions()) == 1


def test_notes(springs):
    system = nested(springs, required_safety_factor=1.5)
    notes = " ".join(texts(AssemblyPDFReport(system)._build_notes()))
    assert "Spring 3 becomes solid" in notes
    assert "below the required 1.5" in notes
    notes = " ".join(texts(AssemblyPDFReport(system, positions=[199, 195])._build_notes()))
    assert "Spring 2 carries no load" in notes
    assert "solid" not in notes


def test_opposing_report(springs, tmp_path):
    a, b, _ = springs
    system = OpposingSprings(left=a, right=b, total_length=140, part_thickness=10)
    report = AssemblyPDFReport(system, positions=[40, 70, 100])
    assert report.forces == pytest.approx([-system.net_force(x).magnitude for x in (40, 70, 100)])
    report.build(str(tmp_path / "report.pdf"))


def test_fit_report_compares_with_the_target(springs, tmp_path):
    fit = fit_assembly_to_curve(ParallelSprings(springs=springs[:2]), DATA_CSV)
    report = AssemblyPDFReport(fit)
    assert report._calculated_loads_at(fit.target_displacement) == pytest.approx(fit.simulated_load, abs=1e-6)
    assert report.safety_factors == pytest.approx(fit.safety_factors)
    assert np.ptp(report.points) == pytest.approx(np.ptp(fit.target_displacement))
    assert "Required vs. calculated load" in texts(report._build_story())
    report.build(str(tmp_path / "report.pdf"))


def test_invalid_input(springs):
    with pytest.raises(ValueError, match="names"):
        AssemblyPDFReport(nested(springs), names=["Only one"])
    with pytest.raises(ValueError, match="two different"):
        AssemblyPDFReport(nested(springs), positions=[150])
    with pytest.raises(ValueError):
        AssemblyPDFReport(nested(springs), positions=[250, 150])
    with pytest.raises(ValueError):
        AssemblyPDFReport(springs[0])
