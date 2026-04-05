# LC Tank Circuit — Interactive Learning Environment

An interactive, mathematically rigorous exploration of LC resonant tank circuits,
built with [Marimo](https://marimo.io/) reactive notebooks.

## What's Inside

### 📘 Notebook 1: [LC Tank Fundamentals](notebooks/01_lc_tank_fundamentals.py)
- Lumped element constitutive relations from first principles
- Ideal LC oscillation & animated energy exchange
- Damped RLC (parallel + series): all three regimes
- Quality factor derivation & ringdown comparison

### 📘 Notebook 2: [Complex Impedance](notebooks/02_complex_impedance.py)
- Phasor transform motivation & element impedances
- Parallel & series RLC impedance derivations
- Interactive Bode plots (magnitude + phase)
- Narrowband approximation & its limits
- Impedance locus animations (complex plane)

### 📘 Notebook 3: [Phasor Injection Dynamics](notebooks/03_phasor_injection_dynamics.py)
- Rotating reference frame visualization
- Injection phasor animation with AM/FM decomposition
- Tank impedance filtering: current → voltage
- Why oscillators strip AM (gain compression)
- Road to Adler's equation

## Running

```bash
# Install dependencies
uv sync

# Launch a notebook
uv run marimo edit notebooks/01_lc_tank_fundamentals.py

# Or run as a web app
uv run marimo run notebooks/01_lc_tank_fundamentals.py
```

## Requirements

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) package manager
