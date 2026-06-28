"""
rocket.py
High-fidelity 3-DOF rocket flight simulation.

Physics improvements over original:
  • ISA 1976 multi-layer atmosphere (temp, pressure, density, speed of sound)
  • Reynolds-number-dependent, component-level Cd (nose, body, fins, base,
    protuberances, wave drag, induced drag)
  • RK4 numerical integrator (vs. Euler)
  • CG shift as propellant burns (affects stability margin)
  • Parachute deployment logic (drogue at apogee, main at altitude)
  • Launch rail / tower constraint (rocket held vertical until off the rail)
  • Wind model with altitude profile (Hellmann power law; plug in real data)
  • Pad/site altitude (MSL offset)
"""

import numpy as np
import math
from atmosphere import Atmosphere
from aerodynamics import AeroModel
from geometry import RocketGeometry, Parachute
from motor import Motor


class Rocket:
    """
    State: position [m, ENU], velocity [m/s], time [s], prop_mass [kg]

    Call update(dt) each step.  Check position[2] < 0 to stop.
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(self, geom: RocketGeometry, motor: Motor,
                 Isp: float = 220.0,
                 launch_rail_length: float = 5.0,
                 wind_speed_mps: float = 0.0,
                 wind_direction_deg: float = 0.0):
        """
        geom               : RocketGeometry describing the rocket
        motor              : Motor instance
        Isp                : specific impulse [s] (from motor datasheet)
        launch_rail_length : effective guided rail length [m]
        wind_speed_mps     : mean surface wind speed [m/s]
        wind_direction_deg : wind coming FROM [degrees, meteorological]
        """
        self.geom   = geom
        self.motor  = motor
        self.Isp    = Isp
        self.atm    = Atmosphere(geom.launch_site_altitude_msl)
        self.aero   = AeroModel(geom)

        # State
        self.position    = np.array([0.0, 0.0, 0.0])   # ENU [m], AGL
        self.velocity    = np.array([0.0, 0.0, 0.0])   # [m/s]
        self.orientation = np.array([0.0, 0.0, 1.0])   # unit vector, initially vertical
        self.time        = 0.0

        # Mass
        self.prop_mass = motor.prop_mass
        self.dry_mass  = geom.dry_mass_kg

        # Rail
        self._rail_length   = launch_rail_length
        self._on_rail       = True
        self._rail_distance = 0.0   # distance traveled along rail

        # Wind (simple Hellmann power-law profile)
        self._wind_speed_ref = wind_speed_mps
        self._wind_dir_deg   = wind_direction_deg
        self._wind_ref_alt   = 10.0   # reference altitude [m]
        self._hellmann_exp   = 0.14   # open terrain

        # Parachute state
        self._deployed_chutes: list = []   # list of Parachute currently deployed
        self._apogee_reached = False
        self._prev_vz        = None        # for apogee detection

        # Logging
        self.log = []   # list of state dicts per step

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def total_mass(self) -> float:
        return self.dry_mass + self.prop_mass

    @property
    def CG_from_nose(self) -> float:
        """
        Linear CG shift: starts at CG_full (or body_length/2 if not given),
        moves aft as propellant burns (propellant assumed near motor, aft ~70%).
        """
        CG_full = (self.geom.CG_from_nose_m
                   if self.geom.CG_from_nose_m is not None
                   else self.geom.body_length * 0.47)
        if self.motor.prop_mass > 0:
            # Fraction of propellant remaining
            frac = self.prop_mass / self.motor.prop_mass
            # Full prop CG is ≈ 80% down the body
            CG_prop_full = self.geom.body_length * 0.80
            # Weighted average
            total_m  = self.dry_mass + self.motor.prop_mass
            CG_full_m = (self.dry_mass * CG_full +
                         self.motor.prop_mass * CG_prop_full) / total_m
            CG_dry_m  = (CG_full_m * total_m -
                         self.motor.prop_mass * CG_prop_full) / self.dry_mass
            # Current CG
            m_prop_now = self.prop_mass
            if self.dry_mass + m_prop_now > 0:
                return (self.dry_mass * CG_dry_m +
                        m_prop_now * CG_prop_full) / (self.dry_mass + m_prop_now)
        return CG_full

    # ── Wind model ────────────────────────────────────────────────────────────

    def wind_at_altitude(self, altitude_agl: float) -> np.ndarray:
        """
        Hellmann power-law wind profile.
        Returns wind velocity vector in ENU [m/s].
        Wind direction is the direction wind is blowing TOWARD (East = 90°).
        Meteorological convention (from): add 180°.
        """
        if self._wind_speed_ref < 0.01:
            return np.zeros(3)

        alt = max(0.1, altitude_agl)
        speed = self._wind_speed_ref * (alt / self._wind_ref_alt) ** self._hellmann_exp

        # Wind toward direction (meteorological "from" + 180)
        toward_deg = self._wind_dir_deg + 180.0
        toward_rad = math.radians(toward_deg)
        return np.array([speed * math.sin(toward_rad),
                         speed * math.cos(toward_rad),
                         0.0])

    # ── Angle of attack ───────────────────────────────────────────────────────

    def _alpha_deg(self, v_relative: np.ndarray) -> float:
        """Angle between rocket axis and relative velocity [degrees]."""
        speed = np.linalg.norm(v_relative)
        if speed < 0.1:
            return 0.0
        cos_a = np.dot(self.orientation, v_relative / speed)
        cos_a = np.clip(cos_a, -1.0, 1.0)
        return math.degrees(math.acos(cos_a))

    # ── Forces ────────────────────────────────────────────────────────────────

    def _compute_forces(self) -> tuple:
        """
        Returns (F_total [N], mdot [kg/s]) at current state.
        Does NOT mutate state.
        """
        alt = self.position[2]
        mass = self.total_mass

        # Thrust
        thrust_mag = self.motor.get_thrust(self.time) if self.prop_mass > 0 else 0.0
        mdot       = thrust_mag / (self.Isp * 9.80665)
        F_thrust   = self.orientation * thrust_mag

        # Gravity (WGS-84 simplified: vary g with altitude)
        g0  = 9.80665
        Re_ = 6_371_000.0   # Earth radius [m]
        msl = alt + self.geom.launch_site_altitude_msl
        g   = g0 * (Re_ / (Re_ + msl)) ** 2
        F_gravity = np.array([0.0, 0.0, -g * mass])

        # Aerodynamics
        wind      = self.wind_at_altitude(alt)
        v_rel     = self.velocity - wind
        alpha     = self._alpha_deg(v_rel)
        speed     = np.linalg.norm(v_rel)
        a_sound   = self.atm.speed_of_sound(alt)
        Mach      = speed / a_sound if a_sound > 0 else 0.0
        mu        = self.atm.dynamic_viscosity(alt)
        rho       = self.atm.density(alt)
        L_ref     = self.geom.body_length
        Re        = rho * speed * L_ref / mu if mu > 1e-12 else 0.0

        F_drag = self.aero.compute_drag_force(
            self.velocity, wind, alt, self.atm, alpha)

        # Parachute drag (if deployed)
        F_chute = np.zeros(3)
        for chute in self._deployed_chutes:
            spd = np.linalg.norm(self.velocity)
            if spd > 0.1:
                F_chute += 0.5 * rho * chute.Cd * chute.area * spd ** 2 * \
                           (-self.velocity / spd)

        # Rail constraint: force vertical and prevent lateral motion
        F_total = F_thrust + F_gravity + F_drag + F_chute
        if self._on_rail:
            # Project force onto rail (vertical) axis only
            F_total = np.array([0.0, 0.0, F_total[2]])

        return F_total, mdot, Mach

    # ── RK4 integrator ────────────────────────────────────────────────────────

    def _derivatives(self, pos, vel, prop_m, time):
        """State derivatives for RK4: d/dt [pos, vel, prop_mass]."""
        # Temporarily set state for force evaluation
        _pos_bak, _vel_bak, _pm_bak, _t_bak = (
            self.position.copy(), self.velocity.copy(), self.prop_mass, self.time)

        self.position  = pos
        self.velocity  = vel
        self.prop_mass = prop_m
        self.time      = time

        F_total, mdot, _ = self._compute_forces()

        # Restore
        self.position  = _pos_bak
        self.velocity  = _vel_bak
        self.prop_mass = _pm_bak
        self.time      = _t_bak

        mass   = self.dry_mass + prop_m
        acc    = F_total / mass if mass > 0 else np.zeros(3)
        d_prop = -mdot

        return vel.copy(), acc, d_prop

    def update(self, dt: float):
        """Advance simulation by dt seconds using RK4."""

        # ── RK4 ──────────────────────────────────────────
        p0 = self.position.copy()
        v0 = self.velocity.copy()
        m0 = self.prop_mass
        t0 = self.time

        dp1, dv1, dm1 = self._derivatives(p0, v0, m0, t0)
        dp2, dv2, dm2 = self._derivatives(p0 + 0.5*dt*dp1,
                                           v0 + 0.5*dt*dv1,
                                           m0 + 0.5*dt*dm1, t0 + 0.5*dt)
        dp3, dv3, dm3 = self._derivatives(p0 + 0.5*dt*dp2,
                                           v0 + 0.5*dt*dv2,
                                           m0 + 0.5*dt*dm2, t0 + 0.5*dt)
        dp4, dv4, dm4 = self._derivatives(p0 + dt*dp3,
                                           v0 + dt*dv3,
                                           m0 + dt*dm3, t0 + dt)

        self.position  = p0 + (dt/6.0) * (dp1 + 2*dp2 + 2*dp3 + dp4)
        self.velocity  = v0 + (dt/6.0) * (dv1 + 2*dv2 + 2*dv3 + dv4)
        dm = (dt/6.0) * (dm1 + 2*dm2 + 2*dm3 + dm4)
        self.prop_mass = max(0.0, m0 + dm)
        self.time      = t0 + dt

        # Clamp to ground before landing
        if self.position[2] < 0.0:
            self.position[2] = 0.0
            self.velocity = np.zeros(3)

        # ── Rail release ──────────────────────────────────
        if self._on_rail:
            self._rail_distance += np.linalg.norm(self.velocity) * dt
            if self._rail_distance >= self._rail_length:
                self._on_rail = False

        # ── Apogee detection ─────────────────────────────
        vz = self.velocity[2]
        if not self._apogee_reached and self._prev_vz is not None:
            if self._prev_vz > 0 and vz <= 0:
                self._apogee_reached = True
                self._deploy_chutes('apogee')
        self._prev_vz = vz

        # ── Altitude-triggered chute deployment ──────────
        if self._apogee_reached and self.position[2] > 0:
            for chute in self.geom.parachutes:
                if (chute.deploy_event == 'altitude'
                        and chute not in self._deployed_chutes
                        and self.position[2] <= chute.deploy_altitude_m):
                    self._deployed_chutes.append(chute)

        # ── Log ───────────────────────────────────────────
        _, _, Mach = self._compute_forces()
        self.log.append({
            'time':       self.time,
            'altitude':   self.position[2],
            'position':   self.position.copy(),
            'velocity':   self.velocity.copy(),
            'speed':      float(np.linalg.norm(self.velocity)),
            'Mach':       Mach,
            'prop_mass':  self.prop_mass,
            'mass':       self.total_mass,
            'CG':         self.CG_from_nose,
            'SM':         self.geom.stability_margin_calibres(self.CG_from_nose),
            'on_rail':    self._on_rail,
            'parachutes': [c.name for c in self._deployed_chutes],
        })

    def _deploy_chutes(self, event: str):
        for chute in self.geom.parachutes:
            if chute.deploy_event == event and chute not in self._deployed_chutes:
                self._deployed_chutes.append(chute)
