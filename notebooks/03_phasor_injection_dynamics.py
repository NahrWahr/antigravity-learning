import marimo

__generated_with = "0.22.4"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.patches import FancyArrowPatch
    import sys, os

    sys.path.insert(0, os.path.dirname(__file__))
    from _utils import (
        COLORS, apply_dark_style,
        parallel_rlc_impedance,
        resonant_frequency, q_factor_parallel,
        format_eng, phasor_from_complex,
    )
    apply_dark_style()
    return (
        mo, np, plt, animation, FancyArrowPatch,
        COLORS,
        parallel_rlc_impedance,
        resonant_frequency, q_factor_parallel,
        format_eng, phasor_from_complex,
    )


@app.cell
def title_cell(mo):
    mo.output.replace(
        mo.md(
            r"""
# 🎯 Notebook 3: Phasor Dynamics & Injection

**Seeing injection locking in rotating vectors.**

This notebook brings everything together. We animate rotating phasors
to show exactly how injecting a signal at a slightly different frequency
creates amplitude and phase modulation — and how the tank's impedance
filters this injection to produce the phase-pulling effect.

---
"""
        )
    )
    return


@app.cell
def section_3_1_text(mo):
    mo.output.replace(
        mo.md(
            r"""
## § 3.1 — The Rotating Reference Frame

### Sinusoids as Rotating Vectors

$$
x(t) = A\cos(\omega t + \phi) = \text{Re}\!\left[A e^{j(\omega t + \phi)}\right]
$$

### The Trick: Factor Out the Carrier

Choose a reference frequency $\omega_0$ and write:

$$
x(t) = \text{Re}\!\left[\underbrace{A e^{j\phi} \cdot e^{j\Delta\omega\,t}}_{\text{slowly varying}} \cdot e^{j\omega_0 t}\right]
$$

In the **rotating reference frame** (co-rotating at $\omega_0$):
- A signal at $\omega_0$ → **stationary** vector
- A signal at $\omega_0 + \Delta\omega$ → **rotates** at rate $\Delta\omega$
"""
        )
    )
    return


@app.cell
def rotating_frame_anim(np, plt, animation, COLORS, mo):
    _nf = 200
    _df = 0.5
    _tmax = 4.0 / _df
    _tf = np.linspace(0, _tmax, _nf)
    _Ao = 1.0
    _Ai = 0.4
    _dw = 2 * np.pi * _df

    _fig, (_axr, _axt) = plt.subplots(1, 2, figsize=(14, 6))

    _lim = 1.6
    _axr.set_xlim(-_lim, _lim)
    _axr.set_ylim(-_lim, _lim)
    _axr.set_aspect("equal")
    _axr.set_xlabel("In-phase")
    _axr.set_ylabel("Quadrature")
    _axr.set_title("Rotating Reference Frame (at $\\omega_0$)")
    _axr.grid(True, alpha=0.2)
    _axr.axhline(0, color=COLORS["grid"], lw=0.5)
    _axr.axvline(0, color=COLORS["grid"], lw=0.5)

    _th = np.linspace(0, 2 * np.pi, 200)
    _axr.plot(np.cos(_th), np.sin(_th), color=COLORS["grid"], lw=0.5, alpha=0.3)
    _axr.annotate("", xy=(_Ao, 0), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.08",
                                  color=COLORS["osc"], lw=2.5))
    _axr.text(_Ao + 0.05, -0.08, "$I_{osc}$", color=COLORS["osc"], fontsize=11)

    _li, = _axr.plot([], [], "-", color=COLORS["inj"], lw=2)
    _hi, = _axr.plot([], [], "o", color=COLORS["inj"], ms=6)
    _lt, = _axr.plot([], [], "-", color=COLORS["total"], lw=2.5)
    _ht, = _axr.plot([], [], "o", color=COLORS["total"], ms=7)

    _trail = [[], []]
    _trl, = _axr.plot([], [], "-", color=COLORS["inj"], lw=0.8, alpha=0.3)
    _txr = _axr.text(0.02, 0.98, "", transform=_axr.transAxes,
                     color=COLORS["text"], fontsize=10, va="top")

    _axt.set_xlim(0, _tmax)
    _axt.set_ylim(-1.6, 1.6)
    _axt.set_xlabel("Time (beat periods)")
    _axt.set_ylabel("Amplitude")
    _axt.set_title("Real-axis Projection (Time Domain)")
    _axt.grid(True, alpha=0.3)

    _td = np.linspace(0, _tmax, 2000)
    _axt.plot(_td, _Ao * np.ones_like(_td), color=COLORS["osc"], lw=1, ls="--",
              alpha=0.5, label="$I_{osc}$")
    _axt.plot(_td, _Ao + _Ai * np.cos(_dw * _td), color=COLORS["total"], lw=1.5,
              alpha=0.4, label="Re{$I_{tot}$}")
    _axt.legend(fontsize=9, loc="upper right")

    _vlt = _axt.axvline(0, color=COLORS["accent"], ls="--", lw=1, alpha=0.7)
    _dt, = _axt.plot([], [], "o", color=COLORS["total"], ms=8, zorder=10)

    def _init():
        _trail[0].clear()
        _trail[1].clear()
        return []

    def _animate(frame):
        _t = _tf[frame]
        _ix = _Ao + _Ai * np.cos(_dw * _t)
        _iy = _Ai * np.sin(_dw * _t)

        _li.set_data([_Ao, _ix], [0, _iy])
        _hi.set_data([_ix], [_iy])
        _lt.set_data([0, _ix], [0, _iy])
        _ht.set_data([_ix], [_iy])

        _trail[0].append(_ix)
        _trail[1].append(_iy)
        _trl.set_data(_trail[0], _trail[1])

        _vlt.set_xdata([_t, _t])
        _dt.set_data([_t], [_ix])

        _txr.set_text(
            f"$\\Delta\\omega\\,t = {_dw * _t / np.pi:.1f}\\pi$\n"
            f"$|I_{{tot}}| = {np.sqrt(_ix**2 + _iy**2):.3f}$\n"
            f"$\\angle I_{{tot}} = {np.degrees(np.arctan2(_iy, _ix)):.1f}°$"
        )
        return _li, _hi, _lt, _ht, _trl, _vlt, _dt, _txr

    _ani = animation.FuncAnimation(_fig, _animate, init_func=_init,
                                    frames=_nf, interval=50, blit=False)
    plt.tight_layout()
    _html = _ani.to_jshtml()
    plt.close(_fig)
    mo.output.replace(mo.Html(_html))
    return


@app.cell
def section_3_2_text(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## § 3.2 — Injection Into a Resonant Tank

### Setup

Tank oscillating at $\omega_0$ with current $I_{osc}$. We inject at
$\omega_{inj} = \omega_0 + \Delta\omega$:

$$
\tilde{I}_{total}(t) = I_{osc} + I_{inj}\,e^{j\Delta\omega\,t}
\quad\text{(rotating frame)}
$$

### The Resultant

$$
|I_{total}(t)| = \sqrt{I_{osc}^2 + I_{inj}^2 + 2I_{osc}I_{inj}\cos(\Delta\omega\,t)}
$$

$$
\phi_{total}(t) = \arctan\!\left(\frac{I_{inj}\sin(\Delta\omega\,t)}{I_{osc} + I_{inj}\cos(\Delta\omega\,t)}\right)
$$
"""
        )
    )
    return


@app.cell
def injection_controls(mo):
    sl_inj_ratio = mo.ui.slider(start=0.05, stop=0.8, step=0.05, value=0.3,
                              label="$I_{inj}/I_{osc}$")
    sl_inj_df = mo.ui.slider(start=0.1, stop=2.0, step=0.1, value=0.5,
                           label="Offset $\\Delta f$ (normalized)")
    mo.output.replace(
        mo.md(f"""
### Interactive: Injection Phasor Animation

{mo.hstack([sl_inj_ratio, sl_inj_df], justify="start", gap=1.5)}
""")
    )
    return sl_inj_ratio, sl_inj_df


@app.cell
def injection_anim(sl_inj_ratio, sl_inj_df, np, plt, animation, COLORS, mo):
    _m = sl_inj_ratio.value
    _dfn = sl_inj_df.value
    _Io = 1.0
    _Ii = _m * _Io
    _dw = 2 * np.pi * _dfn

    _nf = 240
    _nbc = 3
    _tmax = _nbc * 2 * np.pi / _dw
    _tf = np.linspace(0, _tmax, _nf)
    _td = np.linspace(0, _tmax, 3000)

    def _traces(_ta):
        _cx = _Ii * np.cos(_dw * _ta)
        _cy = _Ii * np.sin(_dw * _ta)
        _tx = _Io + _cx
        _ty = _cy
        _mg = np.sqrt(_tx**2 + _ty**2)
        _ph = np.arctan2(_ty, _tx)
        _dp = np.gradient(np.unwrap(_ph), _ta)
        return _tx, _ty, _mg, _ph, _dp

    _txd, _tyd, _mgd, _phd, _dpd = _traces(_td)

    _fig = plt.figure(figsize=(14, 10))
    _gs = _fig.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.35, wspace=0.3)

    _axp = _fig.add_subplot(_gs[0, 0])
    _axc = _fig.add_subplot(_gs[0, 1])
    _axa = _fig.add_subplot(_gs[1, :])
    _axf = _fig.add_subplot(_gs[2, :])

    # Phasor plot
    _plim = 1.0 + _Ii + 0.3
    _axp.set_xlim(-0.3, _plim)
    _axp.set_ylim(-_plim * 0.7, _plim * 0.7)
    _axp.set_aspect("equal")
    _axp.set_xlabel("In-phase")
    _axp.set_ylabel("Quadrature")
    _axp.set_title("Phasor Diagram (Rotating Frame)")
    _axp.grid(True, alpha=0.2)
    _axp.axhline(0, color=COLORS["grid"], lw=0.5)
    _axp.axvline(0, color=COLORS["grid"], lw=0.5)

    _axp.annotate("", xy=(_Io, 0), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="->,head_width=0.1,head_length=0.06",
                                  color=COLORS["osc"], lw=3))
    _axp.text(_Io / 2, -0.08, "$I_{osc}$", color=COLORS["osc"], fontsize=11, ha="center")

    _thc = np.linspace(0, 2 * np.pi, 200)
    _axp.plot(_Io + _Ii * np.cos(_thc), _Ii * np.sin(_thc),
              "--", color=COLORS["inj"], lw=0.8, alpha=0.4)

    _pli, = _axp.plot([], [], "-", color=COLORS["inj"], lw=2)
    _phi, = _axp.plot([], [], "o", color=COLORS["inj"], ms=5)
    _plt_, = _axp.plot([], [], "-", color=COLORS["total"], lw=2.5)
    _pht, = _axp.plot([], [], "o", color=COLORS["total"], ms=7)
    _ptxt = _axp.text(0.02, 0.98, "", transform=_axp.transAxes,
                      color=COLORS["text"], fontsize=9, va="top", family="monospace")

    # Tip trajectory
    _axc.set_xlim(-0.3, _plim)
    _axc.set_ylim(-_plim * 0.7, _plim * 0.7)
    _axc.set_aspect("equal")
    _axc.set_xlabel("Re{$I_{tot}$}")
    _axc.set_ylabel("Im{$I_{tot}$}")
    _axc.set_title("$I_{tot}$ Tip Trajectory")
    _axc.grid(True, alpha=0.2)
    _axc.plot(_txd, _tyd, color=COLORS["total"], lw=0.8, alpha=0.3)
    _cdt, = _axc.plot([], [], "o", color=COLORS["total"], ms=8, zorder=10)

    # AM envelope
    _tbt = _td * _dw / (2 * np.pi)
    _axa.plot(_tbt, _mgd, color=COLORS["total"], lw=1.5, alpha=0.4)
    _axa.axhline(_Io, color=COLORS["osc"], ls="--", lw=1, alpha=0.5, label="$I_{osc}$")
    _axa.set_ylabel("$|I_{total}|$")
    _axa.set_title("Amplitude Modulation (AM)")
    _axa.set_xlim(0, _nbc)
    _axa.grid(True, alpha=0.3)
    _axa.legend(fontsize=9, loc="upper right")
    _avl = _axa.axvline(0, color=COLORS["accent"], ls="--", lw=1, alpha=0.7)
    _adt, = _axa.plot([], [], "o", color=COLORS["total"], ms=8, zorder=10)

    # FM trace
    _axf.plot(_tbt, _dpd / (2 * np.pi), color=COLORS["trace5"], lw=1.5, alpha=0.4)
    _axf.axhline(0, color=COLORS["osc"], ls="--", lw=1, alpha=0.5, label="$\\omega_0$")
    _axf.set_xlabel("Time (beat periods)")
    _axf.set_ylabel("$\\Delta f_{inst}$ (norm)")
    _axf.set_title("Frequency Modulation (FM / Phase Pulling)")
    _axf.set_xlim(0, _nbc)
    _axf.grid(True, alpha=0.3)
    _axf.legend(fontsize=9, loc="upper right")
    _fvl = _axf.axvline(0, color=COLORS["accent"], ls="--", lw=1, alpha=0.7)
    _fdt, = _axf.plot([], [], "o", color=COLORS["trace5"], ms=8, zorder=10)

    def _animate(frame):
        _t = _tf[frame]
        _cx = _Ii * np.cos(_dw * _t)
        _cy = _Ii * np.sin(_dw * _t)
        _tx = _Io + _cx
        _ty = _cy
        _mg = np.sqrt(_tx**2 + _ty**2)
        _pd = np.degrees(np.arctan2(_ty, _tx))

        _pli.set_data([_Io, _tx], [0, _ty])
        _phi.set_data([_tx], [_ty])
        _plt_.set_data([0, _tx], [0, _ty])
        _pht.set_data([_tx], [_ty])
        _ptxt.set_text(f"|I_tot| = {_mg:.3f}\n∠I_tot = {_pd:+.1f}°\nΔωt = {_dw*_t/np.pi:.1f}π")

        _cdt.set_data([_tx], [_ty])

        _tb = _t * _dw / (2 * np.pi)
        _avl.set_xdata([_tb, _tb])
        _adt.set_data([_tb], [_mg])

        _idx = np.argmin(np.abs(_td - _t))
        _fvl.set_xdata([_tb, _tb])
        _fdt.set_data([_tb], [_dpd[_idx] / (2 * np.pi)])

        return (_pli, _phi, _plt_, _pht, _ptxt, _cdt, _avl, _adt, _fvl, _fdt)

    _ani = animation.FuncAnimation(_fig, _animate, frames=_nf, interval=50, blit=False)
    _html = _ani.to_jshtml()
    plt.close(_fig)
    mo.output.replace(mo.Html(_html))
    return


@app.cell
def section_3_3_text(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## § 3.3 — Amplitude & Phase Modulation: Exact Expressions

### AM Envelope

$$
|I_{total}| = I_{osc}\sqrt{1 + 2\frac{I_{inj}}{I_{osc}}\cos(\Delta\omega\,t) + \left(\frac{I_{inj}}{I_{osc}}\right)^2}
$$

For weak injection ($m = I_{inj}/I_{osc} \ll 1$):

$$
|I_{total}| \approx I_{osc}(1 + m\cos\Delta\omega\,t)
$$

### Phase Modulation

$$
\phi(t) = \arctan\!\left(\frac{m\sin\Delta\omega\,t}{1 + m\cos\Delta\omega\,t}\right)
\approx m\sin\Delta\omega\,t
$$

### Instantaneous Frequency Deviation

$$
\boxed{\Delta\omega_{pull,max} = \frac{I_{inj}}{I_{osc}} \cdot \Delta\omega}
$$
"""
        )
    )
    return


@app.cell
def ampm_controls(mo):
    sl_am_ratio = mo.ui.slider(start=0.05, stop=0.8, step=0.05, value=0.2, label="$I_{inj}/I_{osc}$")
    mo.output.replace(
        mo.md(f"""
### Interactive: AM/PM — Exact vs Weak-Injection Approximation

{sl_am_ratio}
""")
    )
    return sl_am_ratio,


@app.cell
def ampm_plot(sl_am_ratio, np, plt, COLORS, mo):
    _m = sl_am_ratio.value
    _Io = 1.0
    _th = np.linspace(0, 4 * np.pi, 2000)

    _tx = _Io + _m * _Io * np.cos(_th)
    _ty = _m * _Io * np.sin(_th)
    _me = np.sqrt(_tx**2 + _ty**2)
    _pe = np.arctan2(_ty, _tx)
    _ma = _Io * (1 + _m * np.cos(_th))
    _pa = _m * np.sin(_th)
    _dpe = np.gradient(np.unwrap(_pe), _th)
    _dpa = _m * np.cos(_th)

    _fig, _axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    _fig.subplots_adjust(hspace=0.12)
    _bp = _th / (2 * np.pi)

    _axes[0].plot(_bp, _me, color=COLORS["total"], lw=2, label="Exact")
    _axes[0].plot(_bp, _ma, color=COLORS["trace2"], lw=1.5, ls="--",
                  label="Weak: $1 + m\\cos\\theta$")
    _axes[0].axhline(_Io, color=COLORS["osc"], ls=":", lw=1, alpha=0.5)
    _axes[0].set_ylabel("$|I_{total}|$")
    _axes[0].set_title(f"AM Envelope ($m = {_m:.2f}$)")
    _axes[0].legend(fontsize=9)
    _axes[0].grid(True, alpha=0.3)

    _axes[1].plot(_bp, np.degrees(_pe), color=COLORS["total"], lw=2, label="Exact")
    _axes[1].plot(_bp, np.degrees(_pa), color=COLORS["trace2"], lw=1.5, ls="--",
                  label="Weak: $m\\sin\\theta$")
    _axes[1].axhline(0, color=COLORS["grid"], lw=0.5)
    _axes[1].set_ylabel("$\\phi$ (degrees)")
    _axes[1].set_title("Phase Modulation")
    _axes[1].legend(fontsize=9)
    _axes[1].grid(True, alpha=0.3)

    _axes[2].plot(_bp, _dpe, color=COLORS["total"], lw=2, label="Exact")
    _axes[2].plot(_bp, _dpa, color=COLORS["trace2"], lw=1.5, ls="--",
                  label="Weak: $m\\cos\\theta$")
    _axes[2].axhline(0, color=COLORS["grid"], lw=0.5)
    _axes[2].set_xlabel("Beat periods")
    _axes[2].set_ylabel("$d\\phi/d(\\Delta\\omega t)$")
    _axes[2].set_title("Instantaneous Frequency Deviation")
    _axes[2].legend(fontsize=9)
    _axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    mo.output.replace(mo.vstack([
        _fig,
        mo.md(f"""
| Metric | Exact ($m = {_m:.2f}$) | Weak approx |
|---|---|---|
| Peak amplitude | {np.max(_me):.4f} | {_Io*(1+_m):.4f} |
| Min amplitude | {np.min(_me):.4f} | {_Io*(1-_m):.4f} |
| Peak phase | {np.degrees(np.max(_pe)):.2f}° | {np.degrees(_m):.2f}° |
| Max freq dev | {np.max(_dpe):.4f}$\\Delta\\omega$ | {_m:.4f}$\\Delta\\omega$ |
"""),
    ]))
    plt.close(_fig)
    return


@app.cell
def section_3_4_text(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## § 3.4 — Tank Filtering: Current → Voltage

$$
V_{tank}(\omega) = Z(\omega) \cdot I_{total}(\omega)
$$

The injection current at $\omega_0 + \Delta\omega$ sees
$Z(\omega_0 + \Delta\omega) \neq R_p$:

- **Magnitude**: $|Z| < R_p$ → injected signal is **attenuated**
- **Phase**: $\angle Z \neq 0$ → signal gets **additional rotation**

This extra phase rotation is the mechanism behind **Adler's equation**.
"""
        )
    )
    return


@app.cell
def tank_filter_controls(mo):
    sl_filt_Q = mo.ui.slider(start=2, stop=50, step=1, value=10, label="Tank Q")
    sl_filt_dp = mo.ui.slider(start=0.1, stop=20, step=0.1, value=5.0, label="$\\Delta f / f_0$ (%)")
    sl_filt_r = mo.ui.slider(start=0.05, stop=0.5, step=0.05, value=0.2, label="$I_{inj}/I_{osc}$")
    mo.output.replace(
        mo.md(f"""
### Interactive: Current vs Voltage Phasors

See how the tank impedance transforms the injection phasor:

{mo.hstack([sl_filt_Q, sl_filt_dp, sl_filt_r], justify="start", gap=1.5)}
""")
    )
    return sl_filt_Q, sl_filt_dp, sl_filt_r


@app.cell
def tank_filter_anim(sl_filt_Q, sl_filt_dp, sl_filt_r, np, plt, animation, COLORS, mo):
    _Q = sl_filt_Q.value
    _dfrac = sl_filt_dp.value / 100.0
    _m = sl_filt_r.value
    _Io = 1.0
    _Ii = _m * _Io

    _wr = 1 + _dfrac
    _det = _wr - 1.0 / _wr
    _Zn = 1.0 / (1 + 1j * _Q * _det)
    _Zm = np.abs(_Zn)
    _Zp = np.angle(_Zn)

    _Vi = _Ii * _Zm
    _dw = 2 * np.pi * 0.5
    _nf = 200
    _nbc = 3
    _tmax = _nbc * 2 * np.pi / _dw
    _tf = np.linspace(0, _tmax, _nf)

    _fig, (_axc, _axv) = plt.subplots(1, 2, figsize=(14, 7))

    _plim = 1.5
    for _ax, _tt in [(_axc, "Current Phasors ($I_{tot}$)"),
                      (_axv, f"Voltage Phasors | $|Z/R_p|={_Zm:.3f}$, $\\angle Z={np.degrees(_Zp):.1f}°$")]:
        _ax.set_xlim(-0.3, _plim)
        _ax.set_ylim(-_plim * 0.7, _plim * 0.7)
        _ax.set_aspect("equal")
        _ax.set_xlabel("In-phase")
        _ax.set_ylabel("Quadrature")
        _ax.set_title(_tt)
        _ax.grid(True, alpha=0.2)
        _ax.axhline(0, color=COLORS["grid"], lw=0.5)
        _ax.axvline(0, color=COLORS["grid"], lw=0.5)
        _ax.annotate("", xy=(_Io, 0), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="->", color=COLORS["osc"], lw=2.5))

    _thc = np.linspace(0, 2 * np.pi, 200)
    _axc.plot(_Io + _Ii * np.cos(_thc), _Ii * np.sin(_thc),
              "--", color=COLORS["inj"], lw=0.8, alpha=0.4)
    _axv.plot(_Io + _Vi * np.cos(_thc), _Vi * np.sin(_thc),
              "--", color=COLORS["voltage"], lw=0.8, alpha=0.4)

    _cli, = _axc.plot([], [], "-", color=COLORS["inj"], lw=2)
    _cdi, = _axc.plot([], [], "o", color=COLORS["inj"], ms=5)
    _clt, = _axc.plot([], [], "-", color=COLORS["total"], lw=2.5)
    _cdt, = _axc.plot([], [], "o", color=COLORS["total"], ms=7)

    _vli, = _axv.plot([], [], "-", color=COLORS["voltage"], lw=2)
    _vdi, = _axv.plot([], [], "o", color=COLORS["voltage"], ms=5)
    _vlt, = _axv.plot([], [], "-", color=COLORS["total"], lw=2.5)
    _vdt, = _axv.plot([], [], "o", color=COLORS["total"], ms=7)

    def _animate(frame):
        _t = _tf[frame]
        _ang = _dw * _t

        _cx = _Io + _Ii * np.cos(_ang)
        _cy = _Ii * np.sin(_ang)
        _cli.set_data([_Io, _cx], [0, _cy])
        _cdi.set_data([_cx], [_cy])
        _clt.set_data([0, _cx], [0, _cy])
        _cdt.set_data([_cx], [_cy])

        _va = _ang + _Zp
        _vx = _Io + _Vi * np.cos(_va)
        _vy = _Vi * np.sin(_va)
        _vli.set_data([_Io, _vx], [0, _vy])
        _vdi.set_data([_vx], [_vy])
        _vlt.set_data([0, _vx], [0, _vy])
        _vdt.set_data([_vx], [_vy])

        return _cli, _cdi, _clt, _cdt, _vli, _vdi, _vlt, _vdt

    _ani = animation.FuncAnimation(_fig, _animate, frames=_nf, interval=50, blit=False)
    plt.tight_layout()
    _html = _ani.to_jshtml()
    plt.close(_fig)
    mo.output.replace(mo.Html(_html))
    return


@app.cell
def section_3_5_text(mo):
    mo.output.replace(
        mo.md(
            r"""
---

## § 3.5 — Why Oscillators Strip Away AM

### The Key Insight

In a free-running oscillator, the active device provides negative resistance
$-G_m$. The oscillation amplitude is set by **gain compression** — as
amplitude grows, $G_m$ compresses until gain equals loss.

$$
|V_{tank}| \uparrow \;\Rightarrow\; G_m \downarrow \;\Rightarrow\; \text{amplitude corrects down}
$$

### Consequence for Injection

The rotating injection phasor creates both **AM and PM**. But the oscillator's
amplitude-limiting mechanism **suppresses the AM**. Only the **phase modulation**
survives — the "phase pulling" effect.

### The Road to Adler's Equation

$$
\boxed{\frac{d\phi}{dt} = \Delta\omega - \omega_L \sin\phi}
$$

where:
- $\phi$ = phase difference between oscillator and injection
- $\Delta\omega = \omega_{inj} - \omega_0$
- $\omega_L = \frac{\omega_0}{2Q}\frac{I_{inj}}{I_{osc}}$ = **locking range**

When $|\Delta\omega| < \omega_L$: oscillator **locks** ($d\phi/dt = 0$).

When $|\Delta\omega| > \omega_L$: oscillator is **pulled** but not locked,
with beat frequency $\omega_{beat} = \sqrt{\Delta\omega^2 - \omega_L^2}$.

> This will be explored in **Notebook 4**.

---

## Summary

| Concept | Expression |
|---|---|
| Rotating frame | $\tilde{I}_{tot}(t) = I_{osc} + I_{inj}e^{j\Delta\omega t}$ |
| AM envelope | $I_{osc}\sqrt{1 + 2m\cos\Delta\omega t + m^2}$ |
| Phase modulation | $\arctan\frac{m\sin\Delta\omega t}{1 + m\cos\Delta\omega t}$ |
| Weak injection AM | $I_{osc}(1 + m\cos\Delta\omega t)$ |
| Weak injection PM | $m\sin\Delta\omega t$ |
| Tank filtering | Attenuates + phase-shifts injection |
| Locking range | $\omega_L = \frac{\omega_0}{2Q}\frac{I_{inj}}{I_{osc}}$ |
"""
        )
    )
    return


if __name__ == "__main__":
    app.run()
