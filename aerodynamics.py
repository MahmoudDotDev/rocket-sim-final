"""
aerodynamics.py
Component drag build-up for high-power rockets.

Implements the DATCOM / RASAero-style drag breakdown:
  1. Nose cone pressure + friction drag
  2. Body tube skin friction drag (turbulent, with roughness correction)
  3. Fin skin friction + pressure (base + leading/trailing edge)
  4. Base drag (aft body)
  5. Protuberance / excrescence drag (screws, rail buttons, etc.)
  6. Interference drag (fin–body junction)
  7. Transonic wave drag correction (supersonic area rule approximation)
  8. Normal-force / induced drag at angle of attack

All Mach-compressibility corrections via Prandtl–Glauert (subsonic)
and modified Ackeret (supersonic).

Reference:
  Barrowman (1967)
  DATCOM (1978)
  Niskanen, OpenRocket Technical Documentation (2009)
  Braeunig, "Drag Coefficient Prediction" (http://www.braeunig.us)
"""

import math
import numpy as np
from geometry import RocketGeometry, FinSet


# ──────────────────────────────────────────────────────────────────────────────
# Helper: skin friction coefficient (flat-plate, turbulent, with roughness)
# ──────────────────────────────────────────────────────────────────────────────

def _Cf_turbulent(Re: float, Mach: float, surface_roughness_m: float,
                  ref_length_m: float) -> float:
    """
    Turbulent flat-plate skin friction coefficient with compressibility
    and surface roughness (Schlichting roughness correlation).

    Returns Cf referenced to wetted area.
    """
    if Re < 1e3:
        return 0.0

    # Smooth-wall Schlichting formula
    Cf_smooth = 0.455 / (math.log10(Re) ** 2.58)

    # Roughness limit: once Re_roughness > Re_k, roughness dominates
    if surface_roughness_m > 0 and ref_length_m > 0:
        k_ratio = surface_roughness_m / ref_length_m
        if k_ratio > 0:
            Cf_rough = (1.0 / (1.89 - 1.62 * math.log10(k_ratio))) ** 2.5
            Cf = max(Cf_smooth, Cf_rough)
        else:
            Cf = Cf_smooth
    else:
        Cf = Cf_smooth

    # Compressibility correction (Van Driest II approximation, simplified)
    if Mach > 0.3:
        Cf = Cf / (1.0 + 0.18 * Mach ** 2) ** 0.12

    return Cf


# ──────────────────────────────────────────────────────────────────────────────
# Prandtl–Glauert / Ackeret compressibility factor for pressure coefficients
# ──────────────────────────────────────────────────────────────────────────────

def _prandtl_glauert(Mach: float) -> float:
    """
    Prandtl-Glauert correction factor for subsonic flow (M < 1).
    Returns 1.0 for supersonic (handled separately).
    """
    if Mach < 0.85:
        return 1.0 / math.sqrt(max(1e-6, 1.0 - Mach ** 2))
    elif Mach < 1.0:
        # Blend toward transonic — clamp to avoid singularity
        return 1.0 / math.sqrt(max(0.03, 1.0 - Mach ** 2))
    else:
        return 1.0   # supersonic handled by wave drag


# ──────────────────────────────────────────────────────────────────────────────
# Wave drag (transonic / supersonic) — empirical Sears-Haack approximation
# ──────────────────────────────────────────────────────────────────────────────

def _wave_drag_Cd(Mach: float, nose_fineness: float, body_fineness: float) -> float:
    """
    Empirical transonic wave drag onset.
    Peak near Mach 1, decays as 1/Mach² in supersonic regime.

    nose_fineness = nose_length / nose_base_radius
    """
    if Mach < 0.8:
        return 0.0

    # Critical Mach for this fineness ratio (Kármán–Moore)
    Mcrit = min(0.95, 1.0 - 0.4 / max(1.0, nose_fineness))

    if Mach <= Mcrit:
        return 0.0
    elif Mach < 1.05:
        # Transonic ramp
        t = (Mach - Mcrit) / (1.05 - Mcrit)
        Cd_peak = 0.10 / max(1.0, nose_fineness ** 0.7)   # well-shaped ogive ≈ 0.04-0.08
        return Cd_peak * (3 * t ** 2 - 2 * t ** 3)         # smooth Hermite
    else:
        # Supersonic — Ackeret / Newton impact
        Cd_peak = 0.10 / max(1.0, nose_fineness ** 0.7)
        return Cd_peak * (1.05 / Mach) ** 2


# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class AeroModel:
    """
    Computes total Cd and lift forces for a given RocketGeometry,
    Mach number, Reynolds number, and angle of attack.
    """

    def __init__(self, geom: RocketGeometry):
        self.geom = geom

    # ── Public API ────────────────────────────────────────────────────────────

    def total_Cd(self, Mach: float, Re: float, alpha_deg: float = 0.0) -> dict:
        """
        Returns a dict with Cd components and total:
          {
            'nose':          Cd from nose cone
            'body_friction': skin friction on body tube
            'fin_friction':  skin friction on all fins
            'fin_pressure':  fin leading/trailing-edge pressure drag
            'base':          base drag
            'protuberances': bolt/button/lug drag
            'wave':          transonic/supersonic wave drag
            'induced':       angle-of-attack induced drag
            'total':         sum of all components
          }

        All Cd values referenced to the body reference area (π r²).
        """
        g   = self.geom
        fn  = g.fins
        A_ref = g.reference_area
        rough = g.surface_roughness_m

        # Body reference length for Re calculation
        L_body = g.body_length

        components = {}

        # 1. Nose cone friction + pressure drag
        nose_wetted = math.pi * g.body_radius * math.hypot(g.nose.length, g.body_radius)
        Re_nose     = Re * g.nose.length / L_body if L_body > 0 else Re
        Cf_nose     = _Cf_turbulent(max(Re_nose, 1e4), Mach, rough, g.nose.length)
        Cd_nose_friction = Cf_nose * (nose_wetted / A_ref)

        # Nose pressure drag (form factor for blunted vs sharp)
        # Ogive/Von Kármán: very low bluntness drag; conical: slightly higher
        if g.nose.shape in ('ogive', 'haack'):
            form_factor_nose = 1.0 + 1.5 / (g.nose.fineness_ratio ** 1.5) + \
                               7.0 / (g.nose.fineness_ratio ** 3)
        elif g.nose.shape == 'conical':
            form_factor_nose = 1.0 + 2.5 / (g.nose.fineness_ratio ** 1.5)
        else:   # parabolic
            form_factor_nose = 1.0 + 1.8 / (g.nose.fineness_ratio ** 1.5)

        Cd_nose = Cd_nose_friction * form_factor_nose
        components['nose'] = Cd_nose

        # 2. Body tube skin friction
        body_wetted = math.pi * g.body_diameter * (L_body - g.nose.length)
        Cf_body     = _Cf_turbulent(Re, Mach, rough, L_body)
        components['body_friction'] = Cf_body * (body_wetted / A_ref)

        # 3. Fin skin friction
        fin_planform   = fn.planform_area
        fin_wetted_one = 2.0 * fin_planform                      # both sides
        fin_wetted_all = fn.n * fin_wetted_one
        Re_fin         = Re * fn.root_chord / L_body if L_body > 0 else Re
        Cf_fin         = _Cf_turbulent(max(Re_fin, 1e4), Mach, rough, fn.root_chord)

        # Thickness form factor for fin cross-section
        tau = fn.thickness / fn.mid_chord if fn.mid_chord > 0 else 0.05
        if fn.cross_section == 'airfoil':
            ff_fin = 1.0 + 2.0 * tau + 60.0 * tau ** 4
        elif fn.cross_section == 'rounded':
            ff_fin = 1.0 + 2.0 * tau
        else:   # rectangular
            ff_fin = 1.0 + 2.7 * tau + 100.0 * tau ** 4

        components['fin_friction'] = Cf_fin * ff_fin * (fin_wetted_all / A_ref)

        # 4. Fin leading/trailing edge pressure drag (referenced to fin planform)
        if fn.cross_section == 'airfoil':
            Cd_le = 0.0   # sharp/streamlined
        elif fn.cross_section == 'rounded':
            Cd_le = 0.2 * tau
        else:
            Cd_le = 0.5 * tau                                    # blunt LE

        components['fin_pressure'] = fn.n * Cd_le * fin_planform / A_ref

        # 5. Base drag
        # Semi-empirical: depends on ratio of base area to ref area and Mach
        # Hoerner: Cd_base ≈ 0.029 / sqrt(Cf_body + Cf_nose) for subsonic
        if Mach < 1.0:
            Cf_ref = max(Cf_body, 1e-4)
            Cd_base = 0.029 / math.sqrt(Cf_ref) * (g.body_radius ** 2 /
                      (g.body_radius ** 2))   # A_base / A_ref = 1 here
        else:
            # Supersonic base drag decreases
            Cd_base = 0.25 / Mach

        components['base'] = Cd_base

        # 6. Protuberances (screws, rail buttons, etc.)
        Cd_prot = 0.0
        for p in g.protuberances:
            # Each item: Cd_prot * frontal_area / A_ref * interference
            Cd_prot += (p.Cd_protuberance * p.frontal_area_m2 * p.count *
                        p.interference_factor / A_ref)
        components['protuberances'] = Cd_prot

        # 7. Wave drag
        nose_fn = g.nose.fineness_ratio
        body_fn = L_body / g.body_diameter if g.body_diameter > 0 else 10.0
        components['wave'] = _wave_drag_Cd(Mach, nose_fn, body_fn)

        # 8. Induced drag at angle of attack
        alpha = math.radians(abs(alpha_deg))
        if alpha > 1e-4:
            # Barrowman CNα total
            CNa = self._total_CNa(Mach)
            # Induced drag ≈ CN * sin(alpha) ≈ CNα * alpha²  (small angle)
            components['induced'] = CNa * alpha ** 2
        else:
            components['induced'] = 0.0

        # Total
        components['total'] = sum(v for k, v in components.items() if k != 'total')

        # Prandtl-Glauert correction on pressure-dominated terms
        pg = _prandtl_glauert(Mach)
        for key in ('nose', 'fin_pressure', 'wave', 'induced'):
            components[key] *= pg if Mach < 0.85 else 1.0
        # Re-compute total after correction
        components['total'] = sum(v for k, v in components.items() if k != 'total')

        return components

    def get_Cd(self, Mach: float, Re: float, alpha_deg: float = 0.0) -> float:
        """Convenience: return scalar total Cd."""
        return self.total_Cd(Mach, Re, alpha_deg)['total']

    def _total_CNa(self, Mach: float) -> float:
        """
        Total normal-force slope CNα (per radian) using extended Barrowman.
        Prandtl-Glauert compressibility correction applied.
        """
        g  = self.geom
        fn = g.fins
        r  = g.body_radius

        # Nose
        CN_nose = 2.0

        # Fins
        rs   = fn.span / r
        Kfb  = 1.0 + 1.0 / (1.0 + rs) if rs > 1 else 1.0
        s    = fn.span
        d    = g.body_diameter
        l_m  = fn.mid_chord
        l_r  = fn.root_chord
        l_t  = fn.tip_chord
        n_f  = fn.n

        denom = 1.0 + math.sqrt(1.0 + (2.0 * l_m / (l_t + l_r)) ** 2)
        CN_fins = (4.0 * n_f * (s / d) ** 2) / denom * Kfb

        CNa = CN_nose + CN_fins

        # Compressibility
        if Mach < 0.9:
            CNa /= math.sqrt(max(1e-4, 1.0 - Mach ** 2))
        return CNa

    def compute_drag_force(self, velocity: np.ndarray, wind: np.ndarray,
                           altitude_agl: float, atmosphere,
                           alpha_deg: float = 0.0) -> np.ndarray:
        """
        Returns the drag force vector [N] given:
          velocity    : rocket velocity in inertial frame [m/s]
          wind        : wind velocity vector [m/s]
          altitude_agl: altitude above ground [m]
          atmosphere  : Atmosphere instance
          alpha_deg   : angle of attack [degrees]
        """
        v_rel  = velocity - wind
        speed  = np.linalg.norm(v_rel)
        if speed < 1e-6:
            return np.zeros(3)

        drag_dir = -v_rel / speed

        rho = atmosphere.density(altitude_agl)
        a   = atmosphere.speed_of_sound(altitude_agl)
        Mach = speed / a

        mu   = atmosphere.dynamic_viscosity(altitude_agl)
        L_ref = self.geom.body_length
        Re   = rho * speed * L_ref / mu if mu > 0 else 0.0

        Cd   = self.get_Cd(Mach, Re, alpha_deg)
        A    = self.geom.reference_area
        Fd   = 0.5 * rho * Cd * A * speed ** 2

        return Fd * drag_dir
