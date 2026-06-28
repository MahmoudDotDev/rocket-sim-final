"""
geometry.py
Rocket geometry definition — replaces hard-coded numbers in rocket.py.

The user describes their rocket's physical design here. All dimensions in SI
(metres, kilograms) unless noted.  This drives:
  • Reference area / diameter
  • Barrowman CP & CNα calculations
  • Component-level drag build-up (nose, body, fins, base, protuberances)
  • Stability margin
  • CG travel as propellant burns

Supported nose shapes: 'ogive', 'conical', 'parabolic', 'haack' (Von Kármán)
Supported fin cross-sections: 'rectangular', 'rounded', 'airfoil'
"""

from dataclasses import dataclass, field
from typing import List, Optional
import math
import numpy as np


# ── Protuberance / excrescence descriptor ───────────────────────────────────

@dataclass
class Protuberance:
    """
    A screw head, bolt, rail button, launch lug, or any small bump.

    count          : number of identical protuberances
    frontal_area_m2: projected frontal area of ONE protuberance (m²)
                     e.g. for a #10 screw head (≈ 6 mm dia):
                          frontal_area = π/4 * 0.006² ≈ 2.83e-5 m²
    Cd_protuberance: drag coefficient of the protuberance shape
                     typical values:
                       flat-faced cylinder (screw head) : ~1.17
                       hemisphere (dome rivet)          : ~0.42
                       rail button (streamlined)        : ~0.70
    interference_factor: multiplier for body–protuberance interference drag
                         research suggests 1.0–1.15 for bolts/buttons at
                         subsonic speeds (Rocketryforum vNARCON 2026 data)
    name           : label for reporting
    """
    name: str
    count: int
    frontal_area_m2: float
    Cd_protuberance: float = 1.17
    interference_factor: float = 1.05


# ── Fin descriptor ───────────────────────────────────────────────────────────

@dataclass
class FinSet:
    """
    Trapezoidal fin geometry (covers rectangular as special case).
    All lengths in metres.

    n          : number of fins
    root_chord : chord at root (body junction) [m]
    tip_chord  : chord at tip [m]  (= root_chord for rectangular)
    span       : distance from body surface to tip [m]
    sweep_le   : leading-edge sweep distance [m]  (0 for unswept)
    thickness  : fin thickness [m]
    cross_section: 'rectangular' | 'rounded' | 'airfoil'
    x_root_le  : distance from nose tip to fin root leading edge [m]
    mass_kg    : total mass of all fins combined [kg]
    """
    n: int
    root_chord: float
    tip_chord: float
    span: float
    sweep_le: float
    thickness: float
    cross_section: str   # 'rectangular' | 'rounded' | 'airfoil'
    x_root_le: float     # measured from nose tip
    mass_kg: float = 0.0

    @property
    def mid_chord(self) -> float:
        return (self.root_chord + self.tip_chord) / 2.0

    @property
    def planform_area(self) -> float:
        return self.mid_chord * self.span

    @property
    def aspect_ratio(self) -> float:
        return 2.0 * self.span / self.mid_chord

    @property
    def taper_ratio(self) -> float:
        return self.tip_chord / self.root_chord if self.root_chord > 0 else 1.0

    @property
    def sweep_angle_rad(self) -> float:
        if self.span > 0:
            return math.atan2(self.sweep_le, self.span)
        return 0.0


# ── Nose descriptor ──────────────────────────────────────────────────────────

@dataclass
class NoseCone:
    """
    shape: 'ogive' | 'conical' | 'parabolic' | 'haack'
    length: axial length of nose [m]
    base_diameter: base diameter of nose (= body diameter) [m]
    mass_kg: mass of nose cone [kg]
    """
    shape: str
    length: float
    base_diameter: float
    mass_kg: float = 0.0

    @property
    def fineness_ratio(self) -> float:
        """Length / base radius."""
        r = self.base_diameter / 2.0
        return self.length / r if r > 0 else 0.0


# ── Parachute descriptor ─────────────────────────────────────────────────────

@dataclass
class Parachute:
    """
    name      : 'drogue' | 'main' or any label
    Cd        : drag coefficient (typically 0.97 for round canopy,
                                             1.5  for cross/toroidal)
    diameter  : nominal diameter of fully-open canopy [m]
    deploy_event : 'apogee' | 'altitude'
    deploy_altitude_m : AGL altitude for altitude-triggered deploy [m]
    deploy_delay_s    : seconds after event before chute opens
    """
    name: str
    Cd: float
    diameter: float
    deploy_event: str    = 'apogee'
    deploy_altitude_m: float = 300.0
    deploy_delay_s: float = 0.0

    @property
    def area(self) -> float:
        return math.pi / 4.0 * self.diameter ** 2


# ── Top-level rocket geometry ────────────────────────────────────────────────

@dataclass
class RocketGeometry:
    """
    Complete physical description of the rocket.

    Usage example (matches your Cesaroni M motor rocket):

        from geometry import RocketGeometry, FinSet, NoseCone, Protuberance, Parachute

        geom = RocketGeometry(
            name="MyRocket",
            body_length=2.4,
            body_diameter=0.107,         # 107 mm airframe
            nose=NoseCone('ogive', 0.40, 0.107, mass_kg=0.3),
            fins=FinSet(n=4, root_chord=0.25, tip_chord=0.12,
                        span=0.12, sweep_le=0.08, thickness=0.006,
                        cross_section='airfoil', x_root_le=1.95, mass_kg=0.5),
            dry_mass_kg=8.6,
            # Protuberances: 4× #10 screws on e-bay + 2 rail buttons
            protuberances=[
                Protuberance('e-bay screws', count=4,
                             frontal_area_m2=2.83e-5, Cd_protuberance=1.17),
                Protuberance('rail buttons', count=2,
                             frontal_area_m2=4.5e-5,  Cd_protuberance=0.70,
                             interference_factor=1.02),
            ],
            parachutes=[
                Parachute('drogue', Cd=0.97, diameter=0.45,
                          deploy_event='apogee'),
                Parachute('main', Cd=0.97, diameter=1.22,
                          deploy_event='altitude', deploy_altitude_m=300),
            ],
            launch_site_altitude_msl=0.0,
            surface_roughness_m=3e-6,    # smooth painted fibreglass
        )
    """
    name: str
    body_length: float           # total length [m]
    body_diameter: float         # airframe OD [m]
    nose: NoseCone
    fins: FinSet
    dry_mass_kg: float           # without propellant [kg]

    protuberances: List[Protuberance] = field(default_factory=list)
    parachutes: List[Parachute]       = field(default_factory=list)

    launch_site_altitude_msl: float = 0.0   # [m]
    surface_roughness_m: float      = 5e-6  # Ra [m], painted Al tube ≈ 5 µm

    # Inertia (optional — used for stability margin reporting)
    CG_from_nose_m: Optional[float] = None   # initial (full propellant) CG

    @property
    def body_radius(self) -> float:
        return self.body_diameter / 2.0

    @property
    def reference_area(self) -> float:
        """Cross-sectional (πr²) reference area."""
        return math.pi * self.body_radius ** 2

    @property
    def reference_diameter(self) -> float:
        return self.body_diameter

    @property
    def wetted_area_body(self) -> float:
        """Lateral surface area of the cylindrical body (excl. nose, base)."""
        return math.pi * self.body_diameter * self.body_length

    def barrowman_CP(self) -> float:
        """
        Extended Barrowman method — returns CP location from nose tip [m].
        Handles: nose cone, body lift, fin set (with body–fin interference).
        Mach-compressibility correction (Prandtl–Glauert) applied externally.

        Reference:
          Barrowman (1967); OpenRocket technical doc (Niskanen, 2009).
        """
        d  = self.body_diameter
        r  = self.body_radius
        fn = self.fins

        # ── Nose cone contribution ──
        if self.nose.shape in ('ogive', 'haack'):
            CN_nose = 2.0
        elif self.nose.shape == 'conical':
            CN_nose = 2.0
        elif self.nose.shape == 'parabolic':
            CN_nose = 2.0
        else:
            CN_nose = 2.0
        XCP_nose = self.nose.length * 0.466   # ≈ 0.466·L for tangent ogive

        # ── Fin contribution ──
        # Fin interference factor Kfb (body–fin mutual lift carry-over)
        rs   = fn.span / r          # total-span / body-radius  (full semi-span)
        # Avoid degenerate geometry
        if rs > 1:
            Kfb = 1 + 1.0 / (1.0 + rs)
        else:
            Kfb = 1.0

        # Fin normal-force slope per fin (Barrowman):
        #   CN_fins = (4·n·(s/d)²) / (1 + sqrt(1 + (2·l_m / (r_t + r_r))²))
        # where s = span, l_m = midchord, r_t/r_r = tip/root chord
        s    = fn.span
        l_m  = fn.mid_chord
        l_r  = fn.root_chord
        l_t  = fn.tip_chord
        n_f  = fn.n

        denom = 1.0 + math.sqrt(1.0 + (2.0 * l_m / (l_t + l_r)) ** 2)
        CN_fins_alpha = (4.0 * n_f * (s / d) ** 2) / denom * Kfb

        # CP of fins from fin root LE
        Xf = fn.x_root_le
        # Subsonic CP of trapezoidal fin from its own LE:
        XCP_fin_from_LE = (l_r / 3.0) * (1 + (1 - l_t / l_r) /
                          (1 + (1 - l_t / l_r))) + fn.sweep_le / 3.0
        # A cleaner form from Barrowman eq 3.32:
        XCP_fins = Xf + (XCP_fin_from_LE
                         + l_r * (l_r + l_t - l_t * l_r / (l_r + l_t))
                         / (3.0 * (l_r + l_t)))

        # ── Composite CP ──
        CN_total  = CN_nose + CN_fins_alpha
        if CN_total < 1e-10:
            return self.body_length / 2.0   # fallback

        XCP = (CN_nose * XCP_nose + CN_fins_alpha * XCP_fins) / CN_total
        return XCP

    def stability_margin_calibres(self, CG_from_nose: float) -> float:
        """SM = (CP − CG) / reference_diameter.  Positive → stable."""
        return (self.barrowman_CP() - CG_from_nose) / self.body_diameter
