"""
main.py
Rocket simulation runner with full post-processing and plotting.

Run:
    python main.py

Compares simulation output against real flight data (Flight Test.CSV) if present.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import os
import sys
import math

from motor import Motor
from rocket import Rocket
from geometry import RocketGeometry, NoseCone, FinSet, Protuberance, Parachute


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DEFINE YOUR ROCKET GEOMETRY HERE
#     Adjust every number to match your actual rocket.
# ══════════════════════════════════════════════════════════════════════════════

geom = RocketGeometry(
    name="Competition Rocket",

    # ── Airframe ──────────────────────────────────────────────────────────────
    body_length   = 2.40,           # total rocket length [m]
    body_diameter = 0.107,          # airframe outer diameter [m]  (4.2 in → 0.107 m)

    # ── Nose cone ─────────────────────────────────────────────────────────────
    nose = NoseCone(
        shape         = 'ogive',    # 'ogive' | 'conical' | 'parabolic' | 'haack'
        length        = 0.40,       # nose cone length [m]
        base_diameter = 0.107,      # must match body_diameter
        mass_kg       = 0.30,
    ),

    # ── Fin set ───────────────────────────────────────────────────────────────
    fins = FinSet(
        n             = 4,          # number of fins
        root_chord    = 0.250,      # root chord [m]
        tip_chord     = 0.120,      # tip chord  [m]
        span          = 0.120,      # semi-span (body surface to tip) [m]
        sweep_le      = 0.080,      # leading-edge sweep offset [m]
        thickness     = 0.006,      # fin thickness [m]
        cross_section = 'airfoil',  # 'rectangular' | 'rounded' | 'airfoil'
        x_root_le     = 1.95,       # distance nose tip → fin root LE [m]
        mass_kg       = 0.50,
    ),

    # ── Mass budget ───────────────────────────────────────────────────────────
    dry_mass_kg = 8.6,              # rocket without propellant [kg]

    # Initial CG from nose tip (loaded, with motor + propellant) [m]
    # If None, defaults to 47% of body length.  Measure with a balance.
    CG_from_nose_m = 1.10,

    # ── Protuberances ─────────────────────────────────────────────────────────
    # Add every bolt head, rail button, lug, antenna that sticks out.
    protuberances = [
        Protuberance(
            name            = 'e-bay screws (#10)',
            count           = 4,
            frontal_area_m2 = 2.83e-5,   # π/4 * (6 mm)²
            Cd_protuberance = 1.17,      # flat-faced cylinder
            interference_factor = 1.05,
        ),
        Protuberance(
            name            = '1010 rail buttons',
            count           = 2,
            frontal_area_m2 = 4.50e-5,   # measured projected area
            Cd_protuberance = 0.70,      # streamlined button
            interference_factor = 1.02,  # per vNARCON 2026 CFD data
        ),
    ],

    # ── Parachutes ────────────────────────────────────────────────────────────
    parachutes = [
        Parachute(
            name             = 'drogue',
            Cd               = 0.97,
            diameter         = 0.457,    # 18-in drogue [m]
            deploy_event     = 'apogee',
            deploy_delay_s   = 0.5,
        ),
        Parachute(
            name                = 'main',
            Cd                  = 0.97,
            diameter            = 1.219,   # 48-in main [m]
            deploy_event        = 'altitude',
            deploy_altitude_m   = 300.0,   # [m] AGL
        ),
    ],

    # ── Site / surface ────────────────────────────────────────────────────────
    launch_site_altitude_msl = 0.0,     # [m] MSL  (e.g. 1400 for high-desert)
    surface_roughness_m      = 3e-6,    # Ra [m]; 3 µm = smooth painted fibreglass
)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MOTOR
# ══════════════════════════════════════════════════════════════════════════════

MOTOR_FILE = "Cesaroni_9977M2245-P.eng"

if not os.path.exists(MOTOR_FILE):
    print(f"[ERROR] Motor file '{MOTOR_FILE}' not found.")
    print("  Place your .eng file in the same directory as main.py.")
    sys.exit(1)

motor = Motor.load_from_eng(MOTOR_FILE)
print(motor)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SIMULATION PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

DT                 = 0.005       # time step [s]  — RK4 so 5 ms is plenty
ISP                = 220.0       # specific impulse [s]
LAUNCH_RAIL_LENGTH = 5.0         # [m] — keeps rocket vertical until clear

# Wind: set to 0 for calm day; or measured forecast
WIND_SPEED_MPS     = 0.0         # [m/s]
WIND_DIR_DEG       = 270.0       # wind FROM (meteorological, degrees)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  PRE-FLIGHT REPORT
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print(f"  PRE-FLIGHT ANALYSIS — {geom.name}")
print("="*60)
print(f"  Body:          {geom.body_length:.2f} m long × {geom.body_diameter*1000:.0f} mm dia")
print(f"  Dry mass:      {geom.dry_mass_kg:.2f} kg")
print(f"  Prop mass:     {motor.prop_mass:.3f} kg")
print(f"  Total mass:    {geom.dry_mass_kg + motor.prop_mass:.3f} kg")
print(f"  CG (loaded):   {geom.CG_from_nose_m:.3f} m from nose")
print(f"  CP (Barrowman):{geom.barrowman_CP():.3f} m from nose")
SM = geom.stability_margin_calibres(geom.CG_from_nose_m or geom.body_length*0.47)
print(f"  Stability:     {SM:.2f} cal  {'✓ STABLE' if SM >= 1.0 else '⚠ CHECK STABILITY'}")
T_max = float(np.max(motor.thrusts))
m0    = geom.dry_mass_kg + motor.prop_mass
print(f"  Peak thrust:   {T_max:.0f} N")
print(f"  T/W (launch):  {T_max / (m0 * 9.81):.2f}")
print(f"  Total impulse: {motor.total_impulse:.0f} N·s")
print(f"  Burn time:     {motor.burn_time:.2f} s")
print(f"  Protuberances: {len(geom.protuberances)} items")
for p in geom.protuberances:
    print(f"    {p.name}: {p.count}×  (Cd={p.Cd_protuberance}, A={p.frontal_area_m2:.2e} m²)")
print("="*60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# 5.  RUN SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

rocket = Rocket(
    geom               = geom,
    motor              = motor,
    Isp                = ISP,
    launch_rail_length = LAUNCH_RAIL_LENGTH,
    wind_speed_mps     = WIND_SPEED_MPS,
    wind_direction_deg = WIND_DIR_DEG,
)

print("Running simulation...")
MAX_TIME = 300.0   # safety cap [s]

while rocket.time < MAX_TIME:
    rocket.update(DT)
    if rocket.position[2] <= 0.0 and rocket.time > 2.0:
        break

print(f"  Done.  {len(rocket.log)} steps, t = {rocket.time:.2f} s")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  EXTRACT LOG DATA
# ══════════════════════════════════════════════════════════════════════════════

log = rocket.log
times      = [s['time']     for s in log]
altitudes  = [s['altitude'] for s in log]
speeds     = [s['speed']    for s in log]
machs      = [s['Mach']     for s in log]
masses     = [s['mass']     for s in log]
SMs        = [s['SM']       for s in log]
CGs        = [s['CG']       for s in log]


# ══════════════════════════════════════════════════════════════════════════════
# 7.  POST-FLIGHT REPORT
# ══════════════════════════════════════════════════════════════════════════════

max_alt  = max(altitudes)
max_spd  = max(speeds)
max_mach = max(machs)
apogee_t = times[altitudes.index(max_alt)]
min_SM   = min(SMs)

print("\n" + "="*60)
print("  SIMULATION RESULTS")
print("="*60)
print(f"  Apogee:        {max_alt:.1f} m  ({max_alt/0.3048:.0f} ft)  at t={apogee_t:.2f} s")
print(f"  Max speed:     {max_spd:.1f} m/s  ({max_spd/0.3048:.0f} ft/s)")
print(f"  Max Mach:      {max_mach:.3f}")
print(f"  Flight time:   {rocket.time:.1f} s")
print(f"  Min stab. margin: {min_SM:.2f} cal")
print("="*60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# 8.  LOAD REAL FLIGHT DATA (if present)
# ══════════════════════════════════════════════════════════════════════════════

FLIGHT_CSV = "Flight Test.CSV"
real_data  = {}

if os.path.exists(FLIGHT_CSV):
    df = pd.read_csv(FLIGHT_CSV)
    real_t = df["Time (sec)"] - df["Time (sec)"].iloc[0]

    real_data = {
        'time':    real_t.values,
        'alt':    (df["Altitude (ft)"]   * 0.3048).values,
        'vel':    (df["Velocity (ft/sec)"] * 0.3048).values,
        'mach':    df["Mach Number"].values,
        'thrust': (df["Thrust (lb)"]     * 4.44822).values  if "Thrust (lb)"  in df.columns else None,
        'cd':      df["CD"].values                           if "CD"           in df.columns else None,
        'drag':   (df["Drag (lb)"]       * 4.44822).values  if "Drag (lb)"    in df.columns else None,
    }

    # Error metrics
    from scipy.interpolate import interp1d
    f_sim_alt = interp1d(times, altitudes, bounds_error=False, fill_value=0)
    sim_alt_at_real = f_sim_alt(real_data['time'])
    valid = real_data['alt'] > 10   # ignore ground noise
    if valid.any():
        rmse = np.sqrt(np.mean((sim_alt_at_real[valid] - real_data['alt'][valid])**2))
        max_err = np.max(np.abs(sim_alt_at_real[valid] - real_data['alt'][valid]))
        print(f"  Altitude RMSE vs flight data: {rmse:.1f} m")
        print(f"  Altitude max error:           {max_err:.1f} m\n")
else:
    print(f"  (No real flight data found at '{FLIGHT_CSV}' — sim-only plots)\n")


# ══════════════════════════════════════════════════════════════════════════════
# 9.  PLOTS
# ══════════════════════════════════════════════════════════════════════════════

SIM_COLOR  = '#2563EB'   # blue
REAL_COLOR = '#DC2626'   # red

fig = plt.figure(figsize=(16, 20))
fig.suptitle(f"{geom.name} — Flight Simulation", fontsize=15, fontweight='bold')
gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.35)


def _plot(ax, x_sim, y_sim, x_real, y_real, xlabel, ylabel, title, label_real=True):
    ax.plot(x_sim, y_sim, color=SIM_COLOR, lw=1.8, label='Simulation')
    if x_real is not None and y_real is not None:
        ax.plot(x_real, y_real, color=REAL_COLOR, lw=1.4, ls='--', label='Flight data')
        if label_real:
            ax.legend(fontsize=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3)


# 1. Altitude
ax1 = fig.add_subplot(gs[0, 0])
_plot(ax1, times, altitudes,
      real_data.get('time'), real_data.get('alt'),
      'Time (s)', 'Altitude (m)', 'Altitude')

# 2. Velocity
ax2 = fig.add_subplot(gs[0, 1])
_plot(ax2, times, speeds,
      real_data.get('time'), real_data.get('vel'),
      'Time (s)', 'Speed (m/s)', 'Speed')

# 3. Mach
ax3 = fig.add_subplot(gs[1, 0])
_plot(ax3, times, machs,
      real_data.get('time'), real_data.get('mach'),
      'Time (s)', 'Mach', 'Mach Number')
ax3.axhline(1.0, color='gray', ls=':', lw=1, label='Mach 1')

# 4. Drag (Cd breakdown) — sim only
ax4 = fig.add_subplot(gs[1, 1])
from aerodynamics import AeroModel
from atmosphere import Atmosphere
_aero = AeroModel(geom)
_atm  = Atmosphere(geom.launch_site_altitude_msl)

# Compute Cd breakdown at each logged step
cd_total = []; cd_nose = []; cd_body = []; cd_fins = []; cd_base = []; cd_prot = []; cd_wave = []
for s in log:
    alt   = s['altitude']
    spd   = s['speed']
    Mach  = s['Mach']
    rho   = _atm.density(alt)
    mu    = _atm.dynamic_viscosity(alt)
    Re    = rho * spd * geom.body_length / mu if mu > 0 and spd > 0 else 0.0
    breakdown = _aero.total_Cd(Mach, Re, 0.0)
    cd_total.append(breakdown['total'])
    cd_nose.append(breakdown['nose'])
    cd_body.append(breakdown['body_friction'])
    cd_fins.append(breakdown['fin_friction'] + breakdown['fin_pressure'])
    cd_base.append(breakdown['base'])
    cd_prot.append(breakdown['protuberances'])
    cd_wave.append(breakdown['wave'])

ax4.stackplot(times, cd_nose, cd_body, cd_fins, cd_base, cd_prot, cd_wave,
              labels=['Nose', 'Body friction', 'Fins', 'Base', 'Protuberances', 'Wave'],
              alpha=0.75)
if real_data.get('cd') is not None:
    ax4.plot(real_data['time'], real_data['cd'], color='black', lw=1.5,
             ls='--', label='Flight Cd')
ax4.set_xlabel('Time (s)', fontsize=9)
ax4.set_ylabel('Cd (total)', fontsize=9)
ax4.set_title('Drag Coefficient Breakdown', fontsize=10, fontweight='bold')
ax4.legend(fontsize=7, loc='upper right')
ax4.set_ylim(0, max(cd_total) * 1.4 if cd_total else 1)
ax4.grid(True, alpha=0.3)

# 5. Stability margin over time
ax5 = fig.add_subplot(gs[2, 0])
ax5.plot(times, SMs, color='#059669', lw=1.8)
ax5.axhline(1.0, color='orange', ls='--', lw=1, label='1 cal minimum')
ax5.axhline(2.0, color='green',  ls=':',  lw=1, label='2 cal ideal')
ax5.set_xlabel('Time (s)', fontsize=9)
ax5.set_ylabel('Stability Margin (cal)', fontsize=9)
ax5.set_title('Stability Margin (CP – CG)', fontsize=10, fontweight='bold')
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3)

# 6. Mass breakdown over time
ax6 = fig.add_subplot(gs[2, 1])
prop_masses = [s['prop_mass'] for s in log]
dry_arr     = [geom.dry_mass_kg] * len(times)
ax6.stackplot(times, dry_arr, prop_masses,
              labels=['Dry mass', 'Propellant'],
              colors=['#64748B', '#F59E0B'], alpha=0.8)
ax6.set_xlabel('Time (s)', fontsize=9)
ax6.set_ylabel('Mass (kg)', fontsize=9)
ax6.set_title('Mass Over Time', fontsize=10, fontweight='bold')
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3)

# 7. Thrust curve
ax7 = fig.add_subplot(gs[3, 0])
t_thrust = np.linspace(0, motor.burn_time, 500)
F_thrust  = [motor.get_thrust(t) for t in t_thrust]
ax7.plot(t_thrust, F_thrust, color=SIM_COLOR, lw=1.8, label='Motor thrust curve')
if real_data.get('thrust') is not None:
    ax7.plot(real_data['time'], real_data['thrust'], color=REAL_COLOR, lw=1.4,
             ls='--', label='Flight data')
    ax7.legend(fontsize=8)
ax7.set_xlabel('Time (s)', fontsize=9)
ax7.set_ylabel('Thrust (N)', fontsize=9)
ax7.set_title('Thrust Curve', fontsize=10, fontweight='bold')
ax7.grid(True, alpha=0.3)

# 8. Trajectory (3-D top-down if wind, else altitude profile)
ax8 = fig.add_subplot(gs[3, 1])
positions = np.array([s['position'] for s in log])
if WIND_SPEED_MPS > 0.1:
    ax8.plot(positions[:, 0], positions[:, 1], color=SIM_COLOR, lw=1.8)
    ax8.set_xlabel('East (m)', fontsize=9)
    ax8.set_ylabel('North (m)', fontsize=9)
    ax8.set_title('Ground Track (top-down)', fontsize=10, fontweight='bold')
    ax8.set_aspect('equal')
else:
    ax8.plot(times, altitudes, color=SIM_COLOR, lw=1.8)
    ax8.set_xlabel('Time (s)', fontsize=9)
    ax8.set_ylabel('Altitude (m)', fontsize=9)
    ax8.set_title('Altitude Profile', fontsize=10, fontweight='bold')
ax8.grid(True, alpha=0.3)

plt.savefig("simulation_results.png", dpi=150, bbox_inches='tight')
print("  Plots saved → simulation_results.png")
plt.show()
