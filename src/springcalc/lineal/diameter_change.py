"""Change of the coil diameter when a spring is loaded. Lengths in mm.

A compressed coil gets slightly wider because its pitch gets smaller, and an
extended one gets narrower. It depends on the pitch, not on the Poisson
coefficient of the material.
"""
import numpy as np


def diameter_growth(mean_diameter, wire_diameter, pitch, compression):
    """Growth of a compressed coil whose ends can turn freely.

    EN 13906-1, section 9.11 (eq. 18) gives the growth at solid length.
    `compression` goes from 0 (free) to 1 (solid); in between, the growth
    follows the square of the pitch, as in the geometry of a helix."""
    m, d = np.maximum(pitch, wire_diameter), wire_diameter
    at_solid = 0.1 * (m**2 - 0.8 * m * d - 0.2 * d**2) / mean_diameter
    current = m - (m - d) * np.clip(compression, 0.0, 1.0)
    share = (m**2 - current**2) / np.where(m > d, m**2 - d**2, 1.0)
    return at_solid * share


def extended_mean_diameter(mean_diameter, pitch, extended_pitch):
    """Mean diameter of an extended coil whose ends cannot turn (hooks): the
    length of wire and the number of turns stay the same."""
    square = mean_diameter**2 - (extended_pitch**2 - pitch**2) / np.pi**2
    return np.sqrt(np.maximum(square, 0.0))
