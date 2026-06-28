"""
calibrate_cd.py
Back-calculate actual Cd from flight CSV data.

Method: at each timestep in coasting flight (after burnout), the only forces
are gravity and drag.  From accelerometer data:
    F_drag = m * a_measured − m * g   (in 1D vertical)
    Cd(t)  = 2 * F_drag / (rho * A * v²)

Outputs:
  • Measured Cd vs Mach (scatter + polynomial fit)
  • Comparison of measured vs model Cd
  • Recommended Cd0, Cd_peak (transonic bump) values for your geometry.py

Usage:
    python calibrate_cd.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
import os

from atmosphere import Atmosphere
from main import geom

FLIGHT_CSV = "Flight Test.CSV"


def calibrate():
    if not os.path.exists(FLIGHT_CSV):
        print(f"[ERROR] '{FLIGHT_CSV}' not found.")
        return

    df = pd.read_csv(FLIGHT_CSV)
    print("Columns:", list(df.columns))

    t   = (df["Time (sec)"] - df["Time (sec)"].iloc[0]).values
    alt = (df["Altitude (ft)"] * 0.3048).values
    vel = (df["Velocity (ft/sec)"] * 0.3048).values
    mach = df["Mach Number"].values

    # Use provided Cd if available, otherwise back-calculate
    if "CD" in df.columns and "Drag (lb)" in df.columns:
        cd_measured = df["CD"].values
        drag_N      = (df["Drag (lb)"] * 4.44822).values

        print("\n[INFO] Using recorded Cd from flight computer.")
    else:
        # Need acceleration to back-calculate — estimate from velocity
        # Smooth velocity then differentiate
        vel_smooth = savgol_filter(vel, window_length=11, polyorder=3)
        accel = np.gradient(vel_smooth, t)

        atm = Atmosphere(geom.launch_site_altitude_msl)
        A   = geom.reference_area

        # Burnout time (estimate from thrust curve end)
        from motor import Motor
        motor = Motor.load_from_eng("Cesaroni_9977M2245-P.eng")
        t_burnout = motor.burn_time

        # Compute Cd during coast only
        coast_mask = t > t_burnout + 0.5
        cd_measured = np.full_like(t, np.nan)

        for i in np.where(coast_mask)[0]:
            h   = max(0, alt[i])
            rho = atm.density(h)
            v   = vel[i]
            if abs(v) < 1.0:
                continue
            g   = 9.80665
            # Net deceleration = drag/m + g (all decelerating)
            # a = dv/dt (negative in coast)
            # F_drag = -m*(a + g_component)   (upward a is positive)
            # Simplified 1-D:
            m_approx = geom.dry_mass_kg   # coast: no propellant
            F_drag   = m_approx * abs(accel[i]) - m_approx * g * 0.0
            # More careful: during ascent coast v>0
            if v > 0:
                F_drag = m_approx * (-accel[i] - g)   # drag decelerates
            else:
                F_drag = m_approx * (-accel[i] + g)   # drag + gravity both decel
            if F_drag < 0:
                continue
            cd_measured[i] = 2 * F_drag / (rho * A * v**2)

        drag_N = None
        print("\n[INFO] Back-calculated Cd from acceleration data.")

    # ── Poly fit of Cd vs Mach ────────────────────────────────────────────────
    valid = ~np.isnan(cd_measured) & (mach > 0.05) & (cd_measured > 0) & (cd_measured < 2.0)
    if valid.sum() < 5:
        print("[WARNING] Not enough valid data points for curve fit.")
        return

    mach_v = mach[valid]
    cd_v   = cd_measured[valid]

    # Polynomial fit (degree 4 covers transonic bump)
    poly_coeffs = np.polyfit(mach_v, cd_v, deg=4)
    poly_fn     = np.poly1d(poly_coeffs)

    mach_range  = np.linspace(0, max(mach_v)*1.1, 300)
    cd_fit      = poly_fn(mach_range)

    # Identify key values
    Cd_subsonic   = float(poly_fn(0.3))
    Cd_peak_mach  = mach_range[np.argmax(cd_fit)]
    Cd_peak       = float(np.max(cd_fit))

    print(f"\n  Fitted Cd (subsonic, M=0.3):  {Cd_subsonic:.3f}")
    print(f"  Fitted Cd peak:               {Cd_peak:.3f}  at Mach {Cd_peak_mach:.2f}")
    print(f"\n  ← Use these to validate your aerodynamics.py model")

    # Compare with our model's prediction
    from aerodynamics import AeroModel
    _aero = AeroModel(geom)
    from atmosphere import Atmosphere as Atm
    _atm  = Atm(geom.launch_site_altitude_msl)

    model_cd = []
    for M in mach_range:
        # Approximate Re at sea level, subsonic speed
        rho = _atm.density(0)
        mu  = _atm.dynamic_viscosity(0)
        v   = M * _atm.speed_of_sound(0)
        Re  = rho * v * geom.body_length / mu if mu > 0 else 1e6
        model_cd.append(_aero.get_Cd(M, Re))

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Cd Calibration — Flight Data vs Model", fontweight='bold')

    ax = axes[0]
    ax.scatter(mach_v, cd_v, s=8, alpha=0.4, color='#DC2626', label='Flight data')
    ax.plot(mach_range, cd_fit, color='#DC2626', lw=2, label='Polynomial fit')
    ax.plot(mach_range, model_cd, color='#2563EB', lw=2, label='Our Cd model')
    ax.axvline(1.0, color='gray', ls=':', lw=1)
    ax.set_xlabel('Mach')
    ax.set_ylabel('Cd')
    ax.set_title('Cd vs Mach')
    ax.legend(fontsize=9)
    ax.set_ylim(0, max(Cd_peak * 1.5, 0.5))
    ax.grid(True, alpha=0.3)

    # Residuals
    ax2 = axes[1]
    model_at_flight = np.array([
        _aero.get_Cd(m, 1e6) for m in mach_v])
    residuals = cd_v - model_at_flight
    ax2.scatter(mach_v, residuals, s=8, alpha=0.5, color='#7C3AED')
    ax2.axhline(0, color='black', lw=1)
    ax2.axhline(np.mean(residuals), color='orange', ls='--', lw=1.5,
                label=f'Mean bias = {np.mean(residuals):.3f}')
    ax2.set_xlabel('Mach')
    ax2.set_ylabel('Residual (flight − model)')
    ax2.set_title('Model Residuals')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("cd_calibration.png", dpi=150, bbox_inches='tight')
    print("\n  Calibration plot saved → cd_calibration.png")
    plt.show()


if __name__ == "__main__":
    calibrate()
