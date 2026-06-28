"""
atmosphere.py
US Standard Atmosphere 1976 (ISA 1976) — multi-layer model.
Replaces the single-scale-height exponential with the proper
piecewise lapse-rate / isothermal layer equations valid to 86 km.

References:
  NOAA/NASA/USAF, "U.S. Standard Atmosphere, 1976", NASA-TM-X-74335
"""

import math

# ── Layer definitions ────────────────────────────────────────────────────────
# (base_altitude_m, base_temp_K, lapse_rate_K/m, base_pressure_Pa)
_LAYERS = [
    (0,      288.15, -0.0065, 101325.0),   # Troposphere
    (11000,  216.65,  0.0,    22632.1),    # Tropopause
    (20000,  216.65,  0.001,  5474.89),   # Stratosphere 1
    (32000,  228.65,  0.0028, 868.019),   # Stratosphere 2
    (47000,  270.65,  0.0,    110.906),   # Stratopause
    (51000,  270.65, -0.0028, 66.9389),   # Mesosphere 1
    (71000,  214.65, -0.002,  3.95642),   # Mesosphere 2
    (86000,  186.87,  0.0,    0.3734),    # Mesopause (cap)
]

_R     = 287.05287   # J/(kg·K), specific gas constant for dry air
_GAMMA = 1.4         # ratio of specific heats
_g0    = 9.80665     # m/s², standard gravity


def _isa_layer(altitude_m: float):
    """Return (T_K, P_Pa, rho_kg_m3, a_m_s) for a given geometric altitude."""
    h = max(0.0, altitude_m)

    # Find the layer
    layer_idx = 0
    for i in range(len(_LAYERS) - 1, -1, -1):
        if h >= _LAYERS[i][0]:
            layer_idx = i
            break

    h_b, T_b, L, P_b = _LAYERS[layer_idx]
    dh = h - h_b

    if abs(L) < 1e-10:                         # isothermal layer
        T = T_b
        P = P_b * math.exp(-_g0 * dh / (_R * T_b))
    else:                                       # gradient layer
        T = T_b + L * dh
        P = P_b * (T / T_b) ** (-_g0 / (L * _R))

    rho = P / (_R * T)
    a   = math.sqrt(_GAMMA * _R * T)           # speed of sound

    return T, P, rho, a


class Atmosphere:
    """
    Convenient wrapper.  Optionally accepts a launch-site altitude (m)
    so all position[2] values are AGL → the model converts to MSL.

    Usage:
        atm = Atmosphere(launch_site_altitude_msl=1400)
        rho = atm.density(altitude_agl)
        a   = atm.speed_of_sound(altitude_agl)
    """

    def __init__(self, launch_site_altitude_msl: float = 0.0):
        self.site_msl = launch_site_altitude_msl

    def _msl(self, altitude_agl: float) -> float:
        return altitude_agl + self.site_msl

    def temperature(self, altitude_agl: float) -> float:
        """Temperature in K."""
        return _isa_layer(self._msl(altitude_agl))[0]

    def pressure(self, altitude_agl: float) -> float:
        """Pressure in Pa."""
        return _isa_layer(self._msl(altitude_agl))[1]

    def density(self, altitude_agl: float) -> float:
        """Air density in kg/m³."""
        return _isa_layer(self._msl(altitude_agl))[2]

    def speed_of_sound(self, altitude_agl: float) -> float:
        """Speed of sound in m/s."""
        return _isa_layer(self._msl(altitude_agl))[3]

    def dynamic_viscosity(self, altitude_agl: float) -> float:
        """
        Sutherland's formula for dynamic viscosity (Pa·s).
        Valid over ISA temperature range.
        """
        T = self.temperature(altitude_agl)
        mu_ref = 1.716e-5    # Pa·s at T_ref
        T_ref  = 273.15      # K
        S      = 110.4       # K, Sutherland constant
        return mu_ref * (T / T_ref) ** 1.5 * (T_ref + S) / (T + S)

    def reynolds_number(self, altitude_agl: float, speed: float, length: float) -> float:
        """Re = rho * V * L / mu"""
        rho = self.density(altitude_agl)
        mu  = self.dynamic_viscosity(altitude_agl)
        if mu < 1e-12 or length < 1e-6:
            return 0.0
        return rho * speed * length / mu
