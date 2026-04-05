import marimo

__generated_with = "0.22.4"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import sys, os

    sys.path.insert(0, os.path.dirname(__file__))
    from _utils import (
        COLORS, apply_dark_style,
        parallel_rlc_impedance, series_rlc_impedance,
        resonant_frequency, q_factor_parallel, q_factor_series,
        format_eng, phasor_from_complex,
    )
    apply_dark_style()
    return (
        mo, np, plt, animation,
        COLORS,
        parallel_rlc_impedance, series_rlc_impedance,
        resonant_frequency, q_factor_parallel, q_factor_series,
        format_eng, phasor_from_complex,
    )


@app.cell
def title_cell(mo):
    mo.output.replace(
        mo.md(
            r"""
# 🔄 Notebook 2: Complex Impedance & Frequency Response

**From differential equations to the frequency domain.**

In Notebook 1 we solved the time-domain ODE directly. Here we develop
the powerful **phasor / impedance** framework that turns those differential
equations into simple algebra — and reveals the resonance structure
of the tank circuit as geometry in the complex plane.

---
"""
        )
    )
    return


@app.cell
def section_2_1_text(mo):
    mo.output.replace(
        mo.md(
            r"""
## § 2.1 — The Phasor Transform: Why Complex Numbers?

### The Core Idea

Any **steady-state sinusoidal** signal can be written as the real part
of a rotating complex exponential:

$$
v(t) = V_0\cos(\omega t + \phi) = \text{Re}\!\left[\underbrace{V_0 e^{j\phi}}_{\tilde{V}} \cdot e^{j\omega t}\right]
$$

The complex constant $\tilde{V} = V_0 e^{j\phi}$ is the **phasor**.

### Why This Is Powerful

$$
\frac{d}{dt} \;\longleftrightarrow\; j\omega
\qquad\qquad
\int dt \;\longleftrightarrow\; \frac{1}{j\omega}
$$

### Element Impedances

| Element | Time Domain | Impedance $Z = \tilde{V}/\tilde{I}$ |
|---|---|---|
| Resistor | $v = Ri$ | $Z_R = R$ |
| Inductor | $v = L\frac{di}{dt}$ | $Z_L = j\omega L$ |
| Capacitor | $i = C\frac{dv}{dt}$ | $Z_C = \frac{1}{j\omega C}$ |

- $Z_L$ is **purely imaginary positive** — voltage *leads* current by 90°
- $Z_C$ is **purely imaginary negative** — voltage *lags* current by 90°
- At $\omega = \omega_0$: $|Z_L| = |Z_C|$ and they **cancel** (resonance)
"""
        )
    )
    return


@app.cell
def impedance_vector_controls(mo):
    sl_vec_L = mo.ui.slider(start=1, stop=50, step=1, value=10, label="L (nH)")
    sl_vec_C = mo.ui.slider(start=1, stop=50, step=1, value=10, label="C (pF)")
    sl_vec_R = mo.ui.slider(start=10, stop=2000, step=10, value=500, label="R (Ω)")
    mo.output.replace(
        mo.md(f"""
### Interactive: Element Impedances on the Complex Plane

Watch $Z_L$ (teal, positive imaginary) and $Z_C$ (gold, negative imaginary) as
frequency sweeps through resonance.

{mo.hstack([sl_vec_L, sl_vec_C, sl_vec_R], justify="start", gap=1.5)}
""")
    )
    return sl_vec_L, sl_vec_C, sl_vec_R


@app.cell
def impedance_vector_anim(sl_vec_L, sl_vec_C, sl_vec_R, np, plt, animation, COLORS, mo,
                           resonant_frequency):
    _L = sl_vec_L.value * 1e-9
    _C = sl_vec_C.value * 1e-12
    _R = sl_vec_R.value
    _w0 = resonant_frequency(_L, _C)

    _nf = 120
    _ws = np.geomspace(0.2 * _w0, 5 * _w0, _nf)

    _fig, _ax = plt.subplots(figsize=(8, 8))
    _lim = max(_w0 * _L * 3, _R * 1.5)

    _ax.set_xlim(-_lim * 0.3, _lim * 1.2)
    _ax.set_ylim(-_lim, _lim)
    _ax.set_aspect("equal")
    _ax.set_xlabel("Re{Z} (Ω)")
    _ax.set_ylabel("Im{Z} (Ω)")
    _ax.set_title("Element Impedances vs Frequency")
    _ax.axhline(0, color=COLORS["grid"], lw=0.5)
    _ax.axvline(0, color=COLORS["grid"], lw=0.5)
    _ax.grid(True, alpha=0.2)

    # Static R arrow
    _ax.annotate("", xy=(_R, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=COLORS["resistor"], lw=2.5))
    _ax.text(_R / 2, -_lim * 0.06, f"$Z_R = {_R}\\,Ω$",
             color=COLORS["resistor"], ha="center", fontsize=10)

    # Dynamic ZL, ZC lines
    _lineL, = _ax.plot([], [], "-", color=COLORS["inductor"], lw=2.5)
    _dotL, = _ax.plot([], [], "o", color=COLORS["inductor"], ms=6)
    _lineC, = _ax.plot([], [], "-", color=COLORS["capacitor"], lw=2.5)
    _dotC, = _ax.plot([], [], "o", color=COLORS["capacitor"], ms=6)
    _txtL = _ax.text(0, 0, "", color=COLORS["inductor"], fontsize=9)
    _txtC = _ax.text(0, 0, "", color=COLORS["capacitor"], fontsize=9)
    _txtF = _ax.text(0.02, 0.98, "", transform=_ax.transAxes,
                     color=COLORS["text"], fontsize=11, va="top", fontweight="bold")

    def _anim(frame):
        _w = _ws[frame]
        _zl = _w * _L
        _zc = -1.0 / (_w * _C)

        _lineL.set_data([0, 0], [0, _zl])
        _dotL.set_data([0], [_zl])
        _lineC.set_data([0, 0], [0, _zc])
        _dotC.set_data([0], [_zc])

        _txtL.set_position((_lim * 0.05, _zl / 2))
        _txtL.set_text(f"$Z_L = j{_zl:.0f}\\,Ω$")
        _txtC.set_position((_lim * 0.05, _zc / 2))
        _txtC.set_text(f"$Z_C = -j{abs(_zc):.0f}\\,Ω$")
        _txtF.set_text(f"$\\omega / \\omega_0 = {_w/_w0:.2f}$")
        return _lineL, _dotL, _lineC, _dotC, _txtL, _txtC, _txtF

    _ani = animation.FuncAnimation(_fig, _anim, frames=_nf, interval=60, blit=False)
    _html = _ani.to_jshtml()
    plt.close(_fig)
    mo.output.replace(mo.Html(_html))
    return


@app.cell
def section_2_2_text(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## § 2.2 — RLC Tank Impedance: Full Derivation

### Parallel RLC

$$
Y(\omega) = \frac{1}{R_p} + j\!\left(\omega C - \frac{1}{\omega L}\right)
$$

$$
\boxed{Z_{\parallel}(j\omega) = \frac{R_p}{1 + jQ\!\left(\frac{\omega}{\omega_0} - \frac{\omega_0}{\omega}\right)}}
$$

At resonance: $Z(\omega_0) = R_p$ (purely real, **maximum** magnitude).

### Series RLC

$$
\boxed{Z_{\text{series}}(j\omega) = R_s\!\left[1 + jQ_s\!\left(\frac{\omega}{\omega_0} - \frac{\omega_0}{\omega}\right)\right]}
$$

At resonance: $Z(\omega_0) = R_s$ (purely real, **minimum** magnitude).

> **Dual behavior**: Parallel RLC has maximum $|Z|$ at resonance;
> Series RLC has minimum $|Z|$ at resonance.
"""
        )
    )
    return


@app.cell
def bode_controls(mo):
    sl_bode_L = mo.ui.slider(start=1, stop=50, step=1, value=10, label="L (nH)")
    sl_bode_C = mo.ui.slider(start=1, stop=50, step=1, value=10, label="C (pF)")
    sl_bode_Rp = mo.ui.slider(start=50, stop=5000, step=50, value=1000, label="Rp (Ω)")
    sl_bode_Rs = mo.ui.slider(start=0.5, stop=50, step=0.5, value=5.0, label="Rs (Ω)")
    sl_bode_topo = mo.ui.dropdown(
        options={"Parallel RLC": "parallel", "Series RLC": "series", "Both": "both"},
        value="both", label="Topology",
    )
    mo.output.replace(
        mo.md(f"""
---

## § 2.3 — Interactive Bode Plots

{mo.hstack([sl_bode_L, sl_bode_C], justify="start", gap=1.5)}
{mo.hstack([sl_bode_Rp, sl_bode_Rs], justify="start", gap=1.5)}
{sl_bode_topo}
""")
    )
    return sl_bode_L, sl_bode_C, sl_bode_Rp, sl_bode_Rs, sl_bode_topo


@app.cell
def bode_plot(sl_bode_L, sl_bode_C, sl_bode_Rp, sl_bode_Rs, sl_bode_topo,
              np, plt, COLORS, mo, format_eng,
              parallel_rlc_impedance, series_rlc_impedance,
              resonant_frequency, q_factor_parallel, q_factor_series):
    _L = sl_bode_L.value * 1e-9
    _C = sl_bode_C.value * 1e-12
    _Rp = sl_bode_Rp.value
    _Rs = sl_bode_Rs.value
    _w0 = resonant_frequency(_L, _C)
    _f0 = _w0 / (2 * np.pi)

    _f = np.geomspace(_f0 / 30, _f0 * 30, 2000)
    _w = 2 * np.pi * _f

    _sp = sl_bode_topo.value in ("parallel", "both")
    _ss = sl_bode_topo.value in ("series", "both")

    _fig, (_axm, _axp) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    _fig.subplots_adjust(hspace=0.08)

    _info = f"""
| Parameter | Value |
|---|---|
| $f_0$ | {format_eng(_f0, 'Hz')} |
"""

    if _sp:
        _Zp = parallel_rlc_impedance(_w, _Rp, _L, _C)
        _Qp = q_factor_parallel(_Rp, _L, _C)
        _axm.semilogx(_f / 1e9, 20 * np.log10(np.abs(_Zp)), color=COLORS["trace1"],
                      lw=2, label=f"Parallel ($Q = {_Qp:.1f}$)")
        _axp.semilogx(_f / 1e9, np.angle(_Zp, deg=True), color=COLORS["trace1"],
                      lw=2, label=f"Parallel ($Q = {_Qp:.1f}$)")
        _axm.axhline(20 * np.log10(_Rp) - 3, color=COLORS["trace1"], ls=":", lw=0.8, alpha=0.5)
        _info += f"| $Q_{{\\parallel}}$ | **{_Qp:.2f}** |\n"
        _info += f"| BW (parallel) | {format_eng(_f0/_Qp, 'Hz')} |\n"

    if _ss:
        _Zs = series_rlc_impedance(_w, _Rs, _L, _C)
        _Qs = q_factor_series(_Rs, _L, _C)
        _axm.semilogx(_f / 1e9, 20 * np.log10(np.abs(_Zs)), color=COLORS["trace2"],
                      lw=2, label=f"Series ($Q = {_Qs:.1f}$)")
        _axp.semilogx(_f / 1e9, np.angle(_Zs, deg=True), color=COLORS["trace2"],
                      lw=2, label=f"Series ($Q = {_Qs:.1f}$)")
        _info += f"| $Q_{{series}}$ | **{_Qs:.2f}** |\n"
        _info += f"| BW (series) | {format_eng(_f0/_Qs, 'Hz')} |\n"

    _axm.axvline(_f0 / 1e9, color=COLORS["accent"], ls="--", lw=1, alpha=0.6,
                 label=f"$f_0 = {format_eng(_f0, 'Hz')}$")
    _axp.axvline(_f0 / 1e9, color=COLORS["accent"], ls="--", lw=1, alpha=0.6)
    for _d in [-90, -45, 0, 45, 90]:
        _axp.axhline(_d, color=COLORS["grid"], lw=0.5, alpha=0.3)

    _axm.set_ylabel("|Z| (dBΩ)")
    _axm.set_title("Bode Plot: Magnitude & Phase of Tank Impedance")
    _axm.legend(fontsize=9, loc="best")
    _axm.grid(True, alpha=0.3, which="both")
    _axp.set_xlabel("Frequency (GHz)")
    _axp.set_ylabel("∠Z (degrees)")
    _axp.legend(fontsize=9, loc="best")
    _axp.grid(True, alpha=0.3, which="both")
    _axp.set_ylim(-100, 100)
    plt.tight_layout()

    mo.output.replace(mo.vstack([_fig, mo.md(_info)]))
    plt.close(_fig)
    return


@app.cell
def section_2_4_text(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## § 2.4 — The Narrowband Approximation

Near resonance, let $\omega = \omega_0 + \Delta\omega$ where $|\Delta\omega| \ll \omega_0$:

$$
\frac{\omega}{\omega_0} - \frac{\omega_0}{\omega} \approx \frac{2\Delta\omega}{\omega_0}
$$

Phase of the parallel tank:

$$
\angle Z \approx -\arctan\!\left(2Q\frac{\Delta\omega}{\omega_0}\right)
$$

For small detuning:

$$
\boxed{\theta \approx -\frac{2Q\,\Delta\omega}{\omega_0} = -\frac{2Q\,\Delta f}{f_0}}
$$

This **linear phase-frequency relationship** is the key to injection locking.
"""
        )
    )
    return


@app.cell
def narrowband_controls(mo):
    sl_nb_Q = mo.ui.slider(start=2, stop=50, step=1, value=10, label="Q")
    mo.output.replace(
        mo.md(f"""
### Interactive: Exact vs Narrowband Phase Approximation

{sl_nb_Q}
""")
    )
    return sl_nb_Q,


@app.cell
def narrowband_plot(sl_nb_Q, np, plt, COLORS, mo):
    _Q = sl_nb_Q.value
    _d = np.linspace(-2, 2, 1000)
    _wr = 1 + _d
    _det = _wr - 1.0 / _wr

    _pe = -np.degrees(np.arctan(_Q * _det))
    _pn = -np.degrees(np.arctan(_Q * 2 * _d))
    _pl = -np.degrees(_Q * 2 * _d)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    _ax1.plot(_d * 100, _pe, color=COLORS["trace1"], lw=2, label="Exact")
    _ax1.plot(_d * 100, _pn, color=COLORS["trace2"], lw=2, ls="--", label="Narrowband")
    _ax1.plot(_d * 100, np.clip(_pl, -100, 100), color=COLORS["trace3"],
              lw=1.5, ls=":", label=r"Linear ($\theta \approx -2Q\Delta\omega/\omega_0$)")
    _ax1.set_xlabel("Detuning $\\Delta\\omega/\\omega_0$ (%)")
    _ax1.set_ylabel("Phase (degrees)")
    _ax1.set_title(f"Phase Approximations (Q = {_Q})")
    _ax1.legend(fontsize=9, loc="lower left")
    _ax1.grid(True, alpha=0.3)
    _ax1.set_ylim(-100, 100)
    _ax1.axhline(0, color=COLORS["grid"], lw=0.5)
    _ax1.axvline(0, color=COLORS["grid"], lw=0.5)

    _en = _pn - _pe
    _el = np.clip(_pl, -100, 100) - _pe
    _ax2.plot(_d * 100, _en, color=COLORS["trace2"], lw=2, label="Narrowband error")
    _ax2.plot(_d * 100, _el, color=COLORS["trace3"], lw=1.5, ls=":", label="Linear error")
    _ax2.set_xlabel("Detuning (%)")
    _ax2.set_ylabel("Error (degrees)")
    _ax2.set_title("Approximation Error")
    _ax2.legend(fontsize=9)
    _ax2.grid(True, alpha=0.3)
    _ax2.axhline(0, color=COLORS["grid"], lw=0.5)
    _ax2.axvline(0, color=COLORS["grid"], lw=0.5)

    plt.tight_layout()
    mo.output.replace(mo.vstack([
        _fig,
        mo.md(f"""
The narrowband approximation is excellent within ±10% of resonance.
The linear approximation is valid when $|\\Delta f| \\ll f_0/(2Q)$.
For **Q = {_Q}**, the linear region extends ~±{100/(2*_Q):.1f}% around $f_0$.
"""),
    ]))
    plt.close(_fig)
    return


@app.cell
def section_2_5_text(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## § 2.5 — Impedance Locus on the Complex Plane

Plotting $Z(\omega)$ parametrically as $\omega$ sweeps traces a characteristic
shape in the complex plane.

- **Parallel RLC**: traces a **circle** centered at $(R_p/2, 0)$
- **Series RLC**: traces a **vertical line** at $\text{Re} = R_s$
"""
        )
    )
    return


@app.cell
def nyquist_controls(mo):
    sl_ny_L = mo.ui.slider(start=1, stop=50, step=1, value=10, label="L (nH)")
    sl_ny_C = mo.ui.slider(start=1, stop=50, step=1, value=10, label="C (pF)")
    sl_ny_Rp = mo.ui.slider(start=50, stop=3000, step=50, value=1000, label="Rp (Ω)")
    mo.output.replace(
        mo.md(f"""
### Interactive: Impedance Locus (Parallel RLC)

{mo.hstack([sl_ny_L, sl_ny_C, sl_ny_Rp], justify="start", gap=1.5)}
""")
    )
    return sl_ny_L, sl_ny_C, sl_ny_Rp


@app.cell
def nyquist_anim(sl_ny_L, sl_ny_C, sl_ny_Rp, np, plt, animation, COLORS, mo,
                  parallel_rlc_impedance, resonant_frequency, format_eng):
    _L = sl_ny_L.value * 1e-9
    _C = sl_ny_C.value * 1e-12
    _Rp = sl_ny_Rp.value
    _w0 = resonant_frequency(_L, _C)

    _nf = 150
    _ws = np.geomspace(0.1 * _w0, 10 * _w0, 2000)
    _Za = parallel_rlc_impedance(_ws, _Rp, _L, _C)

    _fig, (_axn, _axf) = plt.subplots(1, 2, figsize=(14, 6))

    _axn.plot(np.real(_Za), np.imag(_Za), color=COLORS["trace1"], lw=1.5, alpha=0.6)
    _axn.set_xlabel("Re{Z} (Ω)")
    _axn.set_ylabel("Im{Z} (Ω)")
    _axn.set_title("Impedance Locus — Complex Plane")
    _axn.set_aspect("equal")
    _axn.grid(True, alpha=0.3)
    _axn.axhline(0, color=COLORS["grid"], lw=0.5)
    _axn.axvline(0, color=COLORS["grid"], lw=0.5)

    _Zr = parallel_rlc_impedance(np.array([_w0]), _Rp, _L, _C)[0]
    _axn.plot(np.real(_Zr), np.imag(_Zr), "o", color=COLORS["accent"],
              ms=10, zorder=10, label=f"$\\omega_0$ ($Z={_Rp}\\,Ω$)")
    _axn.legend(fontsize=9)

    _dn, = _axn.plot([], [], "o", color=COLORS["trace3"], ms=8, zorder=15)
    _tn = _axn.text(0.02, 0.98, "", transform=_axn.transAxes,
                    color=COLORS["text"], fontsize=10, va="top")

    _fg = _ws / (2 * np.pi * 1e9)
    _axf.semilogx(_fg, np.abs(_Za), color=COLORS["trace1"], lw=1.5)
    _axf.set_xlabel("Frequency (GHz)")
    _axf.set_ylabel("|Z| (Ω)", color=COLORS["trace1"])
    _axf.set_title("Magnitude & Phase vs Frequency")
    _axft = _axf.twinx()
    _axft.semilogx(_fg, np.angle(_Za, deg=True), color=COLORS["trace2"], lw=1.5, alpha=0.7)
    _axft.set_ylabel("∠Z (deg)", color=COLORS["trace2"])

    _dm, = _axf.plot([], [], "o", color=COLORS["trace3"], ms=8, zorder=15)
    _dp, = _axft.plot([], [], "s", color=COLORS["trace3"], ms=7, zorder=15)
    _vl = _axf.axvline(0, color=COLORS["trace3"], ls="--", lw=1, alpha=0.5)

    _fidx = np.linspace(0, len(_ws) - 1, _nf, dtype=int)

    def _animate(frame):
        _idx = _fidx[frame]
        _Z = _Za[_idx]
        _fn = _fg[_idx]
        _dn.set_data([np.real(_Z)], [np.imag(_Z)])
        _tn.set_text(f"$f = {_fn:.3f}$ GHz\n$|Z| = {np.abs(_Z):.0f}$ Ω\n$\\angle Z = {np.angle(_Z, deg=True):.1f}°$")
        _dm.set_data([_fn], [np.abs(_Z)])
        _dp.set_data([_fn], [np.angle(_Z, deg=True)])
        _vl.set_xdata([_fn, _fn])
        return _dn, _tn, _dm, _dp, _vl

    _ani = animation.FuncAnimation(_fig, _animate, frames=_nf, interval=60, blit=False)
    plt.tight_layout()
    _html = _ani.to_jshtml()
    plt.close(_fig)
    mo.output.replace(mo.Html(_html))
    return


@app.cell
def nyquist_series_plot(np, plt, COLORS, mo, series_rlc_impedance, resonant_frequency):
    _L = 10e-9
    _C = 10e-12
    _w0 = resonant_frequency(_L, _C)
    _Rs_list = [2, 5, 10, 20]
    _cols = [COLORS["trace1"], COLORS["trace2"], COLORS["trace3"], COLORS["trace4"]]
    _ws = np.geomspace(0.1 * _w0, 10 * _w0, 2000)

    _fig, _ax = plt.subplots(figsize=(8, 7))
    for _Rs, _c in zip(_Rs_list, _cols):
        _Z = series_rlc_impedance(_ws, _Rs, _L, _C)
        _ax.plot(np.real(_Z), np.imag(_Z), color=_c, lw=1.5, label=f"$R_s = {_Rs}\\,Ω$")
        _Zr = series_rlc_impedance(np.array([_w0]), _Rs, _L, _C)[0]
        _ax.plot(np.real(_Zr), np.imag(_Zr), "o", color=_c, ms=8)

    _ax.set_xlabel("Re{Z} (Ω)")
    _ax.set_ylabel("Im{Z} (Ω)")
    _ax.set_title("Series RLC Impedance Locus")
    _ax.legend(fontsize=9)
    _ax.grid(True, alpha=0.3)
    _ax.axhline(0, color=COLORS["grid"], lw=0.5)
    _ax.axvline(0, color=COLORS["grid"], lw=0.5)
    plt.tight_layout()

    mo.output.replace(mo.vstack([
        _fig,
        mo.md(r"""
The series RLC impedance traces a **vertical line** at $\text{Re}(Z) = R_s$.
At resonance, $\text{Im}(Z) = 0$, leaving only the resistance.
"""),
    ]))
    plt.close(_fig)
    return


@app.cell
def summary_cell(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## Summary

| Concept | Parallel RLC | Series RLC |
|---|---|---|
| $Z$ at resonance | $R_p$ (max) | $R_s$ (min) |
| Q factor | $R_p\omega_0 C$ | $\omega_0 L / R_s$ |
| Canonical form | $\frac{R_p}{1+jQ(\omega/\omega_0 - \omega_0/\omega)}$ | $R_s[1+jQ(\omega/\omega_0 - \omega_0/\omega)]$ |
| Narrowband phase | $\theta \approx -2Q\Delta\omega/\omega_0$ | $\theta \approx +2Q\Delta\omega/\omega_0$ |
| Impedance locus | Circle | Vertical line |

**Next**: [Notebook 3 — Phasor Dynamics & Injection →](./03_phasor_injection_dynamics.py)
"""
        )
    )
    return


if __name__ == "__main__":
    app.run()
