"""
fin_flutter.py
Fin flutter velocity analysis.

Computes the flutter boundary velocity Vf for your fin geometry using the
NASA SP-8001 / NACA TN 4197 semi-empirical method.  If the rocket exceeds
Vf, the fins may flutter and fail.

Required inputs:
  • Fin geometry from geometry.py
  • Material shear modulus (G) in Pascals

Run:
    python fin_flutter.py

Reference:
  NASA SP-8001, "Buffeting During Atmospheric Ascent"
  Barrowman, "Fin Flutter" (1967)
  Apogee Components Technical Document
"""

import numpy as np
import math
import matplotlib.pyplot as plt

from geometry import RocketGeometry
from atmosphere import Atmosphere
from main import geom


# ══════════════════════════════════════════════════════════════════════════════
# Material properties — adjust for your fin material
# ══════════════════════════════════════════════════════════════════════════════

MATERIAL = {
    # Shear modulus G [Pa]
    'G4_fiberglass':   3.80e9,   # G10 / FR4 fibreglass
    'carbon_fiber':    30.0e9,   # UD carbon (conservative, in-plane)
    'plywood':         0.62e9,   # 3 mm birch ply (weak axis)
    'aluminium_6061':  26.0e9,
    'delrin_acetal':   1.30e9,
}

# ← Set this to your actual fin material
FIN_MATERIAL_KEY = 'G4_fiberglass'
G = MATERIAL[FIN_MATERIAL_KEY]

print(f"\nFin material: {FIN_MATERIAL_KEY}   G = {G/1e9:.2f} GPa")


# ══════════════════════════════════════════════════════════════════════════════
# Flutter analysis
# ══════════════════════════════════════════════════════════════════════════════

def flutter_velocity(fin, body_diameter_m, altitude_m, G_pa, atmosphere):
    """
    Compute flutter boundary velocity [m/s] using the NASA/Apogee formula:

        Vf = a * sqrt(G / (AR³/(AR+2) * (λ+1)/2 * (t/c)³ * p/p0))

    where:
        a  = speed of sound at altitude
        AR = aspect ratio (= 2*span / mean_chord, doubled for semi-span)
        λ  = taper ratio (tip / root chord)
        t  = fin thickness
        c  = mean chord
        p  = atmospheric pressure
        p0 = sea-level pressure
    """
    a   = atmosphere.speed_of_sound(altitude_m)
    p   = atmosphere.pressure(altitude_m)
    p0  = atmosphere.pressure(0)

    # Full-span aspect ratio (both sides of fin root for a single fin)
    span_full = fin.span * 2          # flutter uses full span
    AR   = span_full ** 2 / fin.planform_area
    lam  = fin.taper_ratio            # λ = ct / cr
    tau  = fin.thickness / fin.mid_chord   # t/c

    # NASA SP-8001 flutter equation
    # Vf/a = sqrt(  G / (p/p0)  *  (AR+2)/AR³  *  2/(λ+1)  *  (t/c)³  ... )
    # Note: this is an approximation; result is sensitive to t/c.
    if tau < 1e-4 or AR < 0.1:
        return float('inf')

    ratio = (G / (p / p0)) * \
            ((AR + 2) / AR ** 3) * \
            (2.0 / (lam + 1.0)) * \
            tau ** 3

    Vf = a * math.sqrt(ratio)
    return Vf


def run_flutter_analysis():
    atm = Atmosphere(geom.launch_site_altitude_msl)
    fn  = geom.fins

    altitudes = np.linspace(0, 12000, 200)
    Vf_list   = []
    a_list    = []

    for alt in altitudes:
        Vf = flutter_velocity(fn, geom.body_diameter, alt, G, atm)
        Vf_list.append(Vf)
        a_list.append(atm.speed_of_sound(alt))

    Vf_arr = np.array(Vf_list)
    a_arr  = np.array(a_list)
    Mf_arr = Vf_arr / a_arr   # flutter Mach number

    min_Vf = np.min(Vf_arr)
    min_alt = altitudes[np.argmin(Vf_arr)]
    min_Mf  = np.min(Mf_arr)

    print(f"\n  Fin geometry:")
    print(f"    Span:        {fn.span*1000:.0f} mm")
    print(f"    Root chord:  {fn.root_chord*1000:.0f} mm")
    print(f"    Tip chord:   {fn.tip_chord*1000:.0f} mm")
    print(f"    Thickness:   {fn.thickness*1000:.1f} mm")
    print(f"    t/c ratio:   {fn.thickness/fn.mid_chord:.3f}")
    print(f"    AR:          {(fn.span*2)**2/fn.planform_area:.2f}")
    print(f"    Taper λ:     {fn.taper_ratio:.2f}")

    print(f"\n  Flutter results ({FIN_MATERIAL_KEY}):")
    print(f"    Min flutter speed: {min_Vf:.0f} m/s  ({min_Vf/0.3048:.0f} ft/s)  at {min_alt:.0f} m alt")
    print(f"    Min flutter Mach:  {min_Mf:.2f}")

    # Safety factor at sea level
    # (compare against your expected max speed from simulation)
    from main import geom as g2
    # Pull max speed from a quick estimate
    max_speed_est = 300   # m/s — replace with actual from main.py sim output
    SF = min_Vf / max_speed_est
    print(f"    Safety factor vs {max_speed_est} m/s max speed: {SF:.2f}x")
    if SF < 1.5:
        print("    ⚠  Safety factor < 1.5 — consider thicker fins or stiffer material!")
    else:
        print("    ✓  Flutter safety factor adequate.")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Fin Flutter Analysis — {FIN_MATERIAL_KEY}", fontweight='bold')

    axes[0].plot(altitudes/1000, Vf_arr, color='#2563EB', lw=2, label='Flutter speed Vf')
    axes[0].axhline(max_speed_est, color='red', ls='--', lw=1.5,
                    label=f'Est. max speed {max_speed_est} m/s')
    axes[0].fill_between(altitudes/1000, Vf_arr, max_speed_est,
                         where=(Vf_arr < max_speed_est),
                         alpha=0.25, color='red', label='Flutter region')
    axes[0].set_xlabel('Altitude (km)')
    axes[0].set_ylabel('Speed (m/s)')
    axes[0].set_title('Flutter Boundary vs Altitude')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(altitudes/1000, Mf_arr, color='#7C3AED', lw=2)
    axes[1].axhline(1.0, color='gray', ls=':', lw=1, label='Mach 1')
    axes[1].set_xlabel('Altitude (km)')
    axes[1].set_ylabel('Flutter Mach Number')
    axes[1].set_title('Flutter Mach vs Altitude')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("fin_flutter.png", dpi=150, bbox_inches='tight')
    print("\n  Flutter plot saved → fin_flutter.png")
    plt.show()


if __name__ == "__main__":
    run_flutter_analysis()
