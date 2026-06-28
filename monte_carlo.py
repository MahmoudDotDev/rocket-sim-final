"""
monte_carlo.py
Monte Carlo dispersion analysis for flight prediction and safety planning.

Varies: motor total impulse, dry mass, Cd offset, wind speed/direction,
        launch angle, site altitude.  Produces:
  • Apogee distribution histogram
  • Landing zone scatter plot
  • Summary statistics (mean, σ, 3σ bounds)

Competition use:
  Run this before your flight day to predict the landing zone ellipse
  and confirm your rocket stays within the waiver area under all
  realistic conditions.

Usage:
    python monte_carlo.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import copy
import multiprocessing
from functools import partial

from motor import Motor
from rocket import Rocket
from geometry import RocketGeometry, NoseCone, FinSet, Protuberance, Parachute

# Import geometry from main.py so parameters stay in sync
from main import geom, MOTOR_FILE, ISP, LAUNCH_RAIL_LENGTH, DT


# ══════════════════════════════════════════════════════════════════════════════
# Monte Carlo configuration
# ══════════════════════════════════════════════════════════════════════════════

N_RUNS = 200   # increase to 500–1000 for final competition report

# Uncertainty parameters (1-sigma, Gaussian unless noted)
SIGMA = {
    'impulse_fraction': 0.03,    # ±3% of total impulse (motor-to-motor variation)
    'dry_mass_kg':      0.15,    # ±150 g mass uncertainty
    'Cd_offset':        0.02,    # ±0.02 absolute Cd (uncertainty in our model)
    'wind_speed_mps':   2.0,     # ±2 m/s wind speed (from forecast uncertainty)
    'wind_dir_deg':     20.0,    # ±20° wind direction
    'launch_angle_deg': 0.5,     # ±0.5° off-vertical launch angle
}

# Mean wind conditions (from forecast or anemometer)
MEAN_WIND_SPEED = 3.0   # m/s
MEAN_WIND_DIR   = 270.0  # from west


def run_one(seed: int) -> dict:
    """Run one simulation with randomly perturbed parameters."""
    rng = np.random.default_rng(seed)

    # Load and perturb motor
    motor = Motor.load_from_eng(MOTOR_FILE)
    impulse_scale = 1.0 + rng.normal(0, SIGMA['impulse_fraction'])
    motor.thrusts = motor.thrusts * impulse_scale

    # Perturb geometry (don't mutate the shared geom)
    import copy
    g = copy.deepcopy(geom)
    g.dry_mass_kg += rng.normal(0, SIGMA['dry_mass_kg'])
    g.dry_mass_kg  = max(g.dry_mass_kg, 1.0)   # sanity floor

    # Wind
    wind_spd = abs(MEAN_WIND_SPEED + rng.normal(0, SIGMA['wind_speed_mps']))
    wind_dir = MEAN_WIND_DIR + rng.normal(0, SIGMA['wind_dir_deg'])

    # Launch angle offset (tilts orientation slightly)
    tilt_deg  = rng.normal(0, SIGMA['launch_angle_deg'])
    tilt_az   = rng.uniform(0, 360)   # random azimuth of tilt

    rocket = Rocket(
        geom               = g,
        motor              = motor,
        Isp                = ISP,
        launch_rail_length = LAUNCH_RAIL_LENGTH,
        wind_speed_mps     = wind_spd,
        wind_direction_deg = wind_dir,
    )

    # Apply launch tilt
    tilt_rad = np.radians(tilt_deg)
    az_rad   = np.radians(tilt_az)
    rocket.orientation = np.array([
        np.sin(tilt_rad) * np.cos(az_rad),
        np.sin(tilt_rad) * np.sin(az_rad),
        np.cos(tilt_rad),
    ])
    rocket.orientation /= np.linalg.norm(rocket.orientation)

    # Cd offset via monkey-patching the aero model
    _base_get_Cd = rocket.aero.get_Cd
    cd_offset = rng.normal(0, SIGMA['Cd_offset'])
    def _perturbed_Cd(Mach, Re, alpha_deg=0.0):
        return max(0.01, _base_get_Cd(Mach, Re, alpha_deg) + cd_offset)
    rocket.aero.get_Cd = _perturbed_Cd

    # Run
    MAX_T = 400.0
    while rocket.time < MAX_T:
        rocket.update(DT)
        if rocket.position[2] <= 0.0 and rocket.time > 2.0:
            break

    log = rocket.log
    altitudes = [s['altitude'] for s in log]
    positions = [s['position'] for s in log]

    return {
        'apogee_m':    max(altitudes),
        'flight_time': rocket.time,
        'landing_x':   positions[-1][0],
        'landing_y':   positions[-1][1],
        'max_mach':    max(s['Mach'] for s in log),
    }


def run_monte_carlo(n_runs: int = N_RUNS) -> list:
    print(f"Running {n_runs} Monte Carlo simulations...")
    seeds = list(range(n_runs))

    # Use multiprocessing if available
    try:
        n_cpu = min(multiprocessing.cpu_count(), 8)
        with multiprocessing.Pool(n_cpu) as pool:
            results = pool.map(run_one, seeds)
    except Exception:
        # Fallback: single-threaded
        results = [run_one(s) for s in seeds]

    return results


def plot_monte_carlo(results: list):
    apogees   = [r['apogee_m']    for r in results]
    land_x    = [r['landing_x']   for r in results]
    land_y    = [r['landing_y']   for r in results]
    flt_times = [r['flight_time'] for r in results]

    mu_a, s_a = np.mean(apogees),   np.std(apogees)
    mu_x, s_x = np.mean(land_x),    np.std(land_x)
    mu_y, s_y = np.mean(land_y),    np.std(land_y)
    ellipse_r  = 3 * np.sqrt(s_x**2 + s_y**2)   # 3-sigma landing radius

    print("\n" + "="*60)
    print("  MONTE CARLO RESULTS")
    print("="*60)
    print(f"  N runs:          {len(results)}")
    print(f"  Apogee:          {mu_a:.0f} ± {s_a:.0f} m  "
          f"({mu_a/0.3048:.0f} ± {s_a/0.3048:.0f} ft)")
    print(f"  3σ apogee range: {mu_a - 3*s_a:.0f} – {mu_a + 3*s_a:.0f} m")
    print(f"  Landing offset:  ({mu_x:.0f}, {mu_y:.0f}) m from pad")
    print(f"  3σ landing radius: {ellipse_r:.0f} m  ({ellipse_r/0.3048:.0f} ft)")
    print(f"  Flight time:     {np.mean(flt_times):.0f} ± {np.std(flt_times):.0f} s")
    print("="*60)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Monte Carlo Dispersion Analysis", fontweight='bold')

    # Apogee histogram
    axes[0].hist(np.array(apogees)/0.3048, bins=30, color='#2563EB', alpha=0.8,
                 edgecolor='white', lw=0.5)
    axes[0].axvline(mu_a/0.3048, color='red', lw=2, label=f'Mean {mu_a/0.3048:.0f} ft')
    axes[0].axvline((mu_a - 3*s_a)/0.3048, color='orange', ls='--', lw=1.5, label='3σ bounds')
    axes[0].axvline((mu_a + 3*s_a)/0.3048, color='orange', ls='--', lw=1.5)
    axes[0].set_xlabel('Apogee (ft)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Apogee Distribution')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Landing scatter
    axes[1].scatter(land_x, land_y, s=8, alpha=0.5, color='#2563EB', label='Landings')
    axes[1].scatter([mu_x], [mu_y], s=80, color='red', zorder=5, label='Mean')
    axes[1].scatter([0], [0], s=100, marker='^', color='black', zorder=5, label='Pad')
    # 3-sigma ellipse
    theta = np.linspace(0, 2*np.pi, 200)
    axes[1].plot(mu_x + 3*s_x*np.cos(theta),
                 mu_y + 3*s_y*np.sin(theta),
                 'r--', lw=1.5, label=f'3σ ellipse ({ellipse_r:.0f} m)')
    axes[1].set_xlabel('East (m)')
    axes[1].set_ylabel('North (m)')
    axes[1].set_title('Landing Zone Scatter')
    axes[1].legend(fontsize=8)
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)

    # Flight time histogram
    axes[2].hist(flt_times, bins=25, color='#059669', alpha=0.8,
                 edgecolor='white', lw=0.5)
    axes[2].set_xlabel('Flight Time (s)')
    axes[2].set_ylabel('Count')
    axes[2].set_title('Flight Time Distribution')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("monte_carlo_results.png", dpi=150, bbox_inches='tight')
    print("  Plots saved → monte_carlo_results.png")
    plt.show()


if __name__ == "__main__":
    results = run_monte_carlo(N_RUNS)
    plot_monte_carlo(results)
