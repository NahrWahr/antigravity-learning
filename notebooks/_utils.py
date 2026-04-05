"""
Shared utilities for the LC Tank Interactive Notebooks.

Provides:
  - Consistent dark-theme plotting configuration
  - Color palette for circuit elements
  - Common impedance / Q-factor computation functions
  - Phasor arrow drawing helpers
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ──────────────────────────────────────────────
# Color Palette  (dark-mode friendly)
# ──────────────────────────────────────────────
COLORS = {
    # Circuit elements
    "resistor": "#FF6B6B",       # warm red
    "inductor": "#4ECDC4",       # teal
    "capacitor": "#FFD93D",      # gold
    # Phasors
    "osc": "#FF6B6B",            # red for oscillator
    "inj": "#4FC3F7",            # sky blue for injection
    "total": "#FFD54F",          # gold for resultant
    "voltage": "#AB47BC",        # purple for voltage
    # Backgrounds & grid
    "bg_dark": "#0D1117",
    "bg_panel": "#161B22",
    "grid": "#21262D",
    "text": "#C9D1D9",
    "text_dim": "#8B949E",
    "accent": "#58A6FF",
    # Trace colors for multi-line plots
    "trace1": "#FF6B6B",
    "trace2": "#4ECDC4",
    "trace3": "#FFD93D",
    "trace4": "#AB47BC",
    "trace5": "#4FC3F7",
    "underdamped": "#4ECDC4",
    "critical": "#FFD93D",
    "overdamped": "#FF6B6B",
    # Energy
    "energy_c": "#FFD93D",       # capacitor energy (gold)
    "energy_l": "#4ECDC4",       # inductor energy (teal)
    "energy_total": "#C9D1D9",   # total energy (light)
}


def apply_dark_style():
    """Apply a consistent dark theme to matplotlib globally."""
    plt.rcParams.update({
        "figure.facecolor": COLORS["bg_dark"],
        "axes.facecolor": COLORS["bg_panel"],
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["text"],
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.color": COLORS["text_dim"],
        "ytick.color": COLORS["text_dim"],
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "text.color": COLORS["text"],
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.5,
        "legend.facecolor": COLORS["bg_panel"],
        "legend.edgecolor": COLORS["grid"],
        "legend.fontsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "font.family": "sans-serif",
        "font.size": 11,
        "lines.linewidth": 2.0,
        "lines.antialiased": True,
        "patch.antialiased": True,
    })


# ──────────────────────────────────────────────
# Impedance Computations
# ──────────────────────────────────────────────

def parallel_rlc_impedance(omega, R, L, C):
    """
    Compute the complex impedance of a parallel RLC tank.

    Z(jω) = 1 / (1/R + 1/(jωL) + jωC)

    Parameters
    ----------
    omega : array_like
        Angular frequency (rad/s).
    R : float
        Parallel resistance (Ω).
    L : float
        Inductance (H).
    C : float
        Capacitance (F).

    Returns
    -------
    Z : ndarray (complex)
        Complex impedance at each frequency.
    """
    omega = np.asarray(omega, dtype=complex)
    jw = 1j * omega
    Y = 1.0 / R + 1.0 / (jw * L) + jw * C
    return 1.0 / Y


def series_rlc_impedance(omega, R, L, C):
    """
    Compute the complex impedance of a series RLC circuit.

    Z(jω) = R + jωL + 1/(jωC)

    Parameters
    ----------
    omega : array_like
        Angular frequency (rad/s).
    R : float
        Series resistance (Ω).
    L : float
        Inductance (H).
    C : float
        Capacitance (F).

    Returns
    -------
    Z : ndarray (complex)
        Complex impedance at each frequency.
    """
    omega = np.asarray(omega, dtype=complex)
    jw = 1j * omega
    return R + jw * L + 1.0 / (jw * C)


def resonant_frequency(L, C):
    """Compute the resonant frequency ω₀ = 1/√(LC) in rad/s."""
    return 1.0 / np.sqrt(L * C)


def q_factor_parallel(R, L, C):
    """Q factor for parallel RLC: Q = Rp × √(C/L) = Rp / (ω₀L) = ω₀RpC."""
    w0 = resonant_frequency(L, C)
    return R * w0 * C


def q_factor_series(R, L, C):
    """Q factor for series RLC: Q = (1/Rs) × √(L/C) = ω₀L/Rs = 1/(ω₀RsC)."""
    w0 = resonant_frequency(L, C)
    return w0 * L / R


def damping_coefficient_parallel(R, C):
    """Damping coefficient α = 1/(2RpC) for parallel RLC."""
    return 1.0 / (2.0 * R * C)


def damping_coefficient_series(R, L):
    """Damping coefficient α = Rs/(2L) for series RLC."""
    return R / (2.0 * L)


def damped_natural_frequency(alpha, omega_0):
    """Damped natural frequency ωd = √(ω₀² - α²). Returns NaN if overdamped."""
    val = omega_0**2 - alpha**2
    if val < 0:
        return np.nan
    return np.sqrt(val)


# ──────────────────────────────────────────────
# Phasor Drawing Helpers
# ──────────────────────────────────────────────

def draw_phasor(ax, origin, tip, color, label=None, lw=2.5, head_width=0.06,
                head_length=0.04, zorder=5):
    """
    Draw a phasor arrow on a matplotlib axis.

    Parameters
    ----------
    ax : matplotlib Axes
    origin : tuple (x, y)
    tip : tuple (x, y)
    color : str
    label : str or None
    """
    arrow = FancyArrowPatch(
        origin, tip,
        arrowstyle=f'->,head_width={head_width},head_length={head_length}',
        color=color,
        linewidth=lw,
        zorder=zorder,
        label=label,
        mutation_scale=15,
    )
    ax.add_patch(arrow)
    return arrow


def phasor_from_complex(z):
    """Convert complex number to (Re, Im) tuple."""
    return (np.real(z), np.imag(z))


def make_dark_figure(nrows=1, ncols=1, figsize=None, **kwargs):
    """Create a figure with dark background and proper styling."""
    apply_dark_style()
    if figsize is None:
        figsize = (10, 6) if ncols == 1 else (14, 6)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, axes


def format_eng(value, unit=""):
    """Format a value with engineering notation (µ, m, k, M, G)."""
    prefixes = [
        (1e-12, "p"), (1e-9, "n"), (1e-6, "µ"), (1e-3, "m"),
        (1.0, ""), (1e3, "k"), (1e6, "M"), (1e9, "G"),
    ]
    for threshold, prefix in reversed(prefixes):
        if abs(value) >= threshold:
            return f"{value/threshold:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"
