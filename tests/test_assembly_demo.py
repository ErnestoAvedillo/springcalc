"""Walkthrough of SeriesSprings and ParallelSprings with the same two springs.

Tables and graph:   python tests/test_assembly_demo.py
Tables only:        pytest -s tests/test_assembly_demo.py
"""
import numpy as np
import pytest
from matplotlib import pyplot as plt

from springcalc import (CompressionSpring, Material, ParallelSprings,
                        SeriesSprings, interactive_backend)


def make_springs():
    # Change these values to experiment
    spring_a = CompressionSpring(Material(material_name="SL"), 2.5)
    spring_a.set_geometry(outer_diameter=30, nr_coils=8, free_length=100)
    spring_b = CompressionSpring(Material(material_name="SL"), 2)
    spring_b.set_geometry(outer_diameter=20, nr_coils=8, free_length=80)
    return spring_a, spring_b


def print_summary(name, item):
    print(f"{name:<10} k = {item.spring_constant.to('N/mm').magnitude:5.2f} N/mm   "
          f"free = {item.free_length.to('mm').magnitude:6.1f} mm   "
          f"solid = {item.solid_length.to('mm').magnitude:5.1f} mm")


def print_table(name, system, steps=9):
    """Compress the system from free to solid length and print each step."""
    print(f"\n{name}\n{'length mm':>10} {'force N':>9} {'A mm':>7} {'B mm':>7}")
    free, solid = system.free_length.to('mm').magnitude, system.solid_length.to('mm').magnitude
    for length in np.linspace(free, solid, steps):
        force, (length_a, length_b) = system.current_system_force(float(length))
        print(f"{length:10.1f} {force.magnitude:9.1f} "
              f"{length_a.magnitude:7.1f} {length_b.magnitude:7.1f}")


def load_curve(system, points=200):
    """Return travel (mm) and force (N) from free to solid length."""
    free, solid = system.free_length.to('mm').magnitude, system.solid_length.to('mm').magnitude
    lengths = np.linspace(free, solid, points)
    forces = [system.current_system_force(float(length))[0].magnitude for length in lengths]
    return free - lengths, forces


def draw_curves(series, parallel):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, system, title in ((axes[0], series, 'Series'), (axes[1], parallel, 'Parallel')):
        axis.plot(*load_curve(system), linewidth=2)
        axis.set_title(f'{title}: load vs travel')
        axis.set_xlabel('Travel (mm)')
        axis.set_ylabel('Load (N)')
        axis.grid(True)
    figure.tight_layout()
    return figure


def test_assembly_demo():
    spring_a, spring_b = make_springs()
    series = SeriesSprings(springs=[spring_a, spring_b])
    parallel = ParallelSprings(springs=[spring_a, spring_b])

    print()
    for name, item in (("Spring A", spring_a), ("Spring B", spring_b),
                       ("Series", series), ("Parallel", parallel)):
        print_summary(name, item)
    print_table("SERIES: same force, travels add up", series)
    print_table("PARALLEL: same plate, forces add up", parallel)

    k_a, k_b = spring_a.spring_constant, spring_b.spring_constant
    # Series is softer than either spring, parallel is stiffer than both
    assert series.spring_constant < min(k_a, k_b)
    assert parallel.spring_constant > max(k_a, k_b)

    # Series: the individual lengths make up the total length
    _, lengths = series.current_system_force(120)
    assert sum(lengths).to('mm').magnitude == pytest.approx(120)

    # Parallel: the individual forces make up the total force
    force, _ = parallel.current_system_force(60)
    assert sum(parallel.spring_forces(60)).magnitude == pytest.approx(force.magnitude)


if __name__ == "__main__":
    test_assembly_demo()
    demo_springs = list(make_springs())
    with interactive_backend(True):
        draw_curves(SeriesSprings(springs=demo_springs), ParallelSprings(springs=demo_springs))
        plt.show()
