"""
motor.py
Motor / propulsion model.
Loads standard RASP .eng files.  Thread-safe via reset() for Monte Carlo.
"""

import numpy as np


class Motor:
    def __init__(self, name: str, prop_mass: float, total_mass: float,
                 times: list, thrusts: list):
        self.name       = name
        self.prop_mass  = prop_mass
        self.total_mass = total_mass

        self.times   = np.array(times,   dtype=float)
        self.thrusts = np.array(thrusts, dtype=float)

        self.burn_time     = float(self.times[-1])
        self._current_idx  = 0   # for fast lookup

        # Derived
        # numpy <2.0 uses trapz, >=2.0 uses trapezoid
        _trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
        self.total_impulse = float(_trapz(self.thrusts, self.times))
        self.avg_thrust    = self.total_impulse / self.burn_time if self.burn_time > 0 else 0.0

    # ── Factory ───────────────────────────────────────────────────────────────

    @staticmethod
    def load_from_eng(file_path: str) -> "Motor":
        with open(file_path, "r") as f:
            lines = f.readlines()

        clean_lines = [l.strip() for l in lines
                       if l.strip() and not l.strip().startswith(";")]

        header = clean_lines[0].split()
        name       = header[0]
        prop_mass  = float(header[4])
        total_mass = float(header[5])

        times, thrusts = [], []
        for line in clean_lines[1:]:
            parts = line.split()
            if len(parts) >= 2:
                times.append(float(parts[0]))
                thrusts.append(float(parts[1]))

        if times[0] != 0.0:
            times.insert(0, 0.0)
            thrusts.insert(0, 0.0)
        if thrusts[-1] != 0.0:
            times.append(times[-1])
            thrusts.append(0.0)

        return Motor(name, prop_mass, total_mass, times, thrusts)

    # ── Core ─────────────────────────────────────────────────────────────────

    def reset(self):
        """Reset index for re-use in Monte Carlo or multi-run scenarios."""
        self._current_idx = 0

    def get_thrust(self, time: float) -> float:
        """Linear-interpolated thrust [N] at time [s]."""
        if time <= 0.0:
            return float(self.thrusts[0])
        if time >= self.burn_time:
            return 0.0

        while (self._current_idx < len(self.times) - 2
               and time > self.times[self._current_idx + 1]):
            self._current_idx += 1

        i  = self._current_idx
        t1, t2 = self.times[i], self.times[i + 1]
        F1, F2 = self.thrusts[i], self.thrusts[i + 1]
        return float(F1 + (time - t1) / (t2 - t1) * (F2 - F1))

    def get_mass_flow(self, time: float, Isp: float = 220.0) -> float:
        """Propellant mass flow rate [kg/s] via thrust / (Isp * g0)."""
        return self.get_thrust(time) / (Isp * 9.80665)

    def mass_at_time(self, time: float, Isp: float = 220.0) -> float:
        """Remaining propellant mass [kg] at time t (numerical integration)."""
        dt   = min(0.005, self.burn_time / 500)
        mass = self.prop_mass
        for t in np.arange(0.0, min(time, self.burn_time), dt):
            mass -= self.get_mass_flow(t, Isp) * dt
        return max(0.0, mass)

    def __repr__(self):
        return (f"Motor({self.name}, total_impulse={self.total_impulse:.0f} N·s, "
                f"avg_thrust={self.avg_thrust:.0f} N, burn={self.burn_time:.2f} s, "
                f"prop_mass={self.prop_mass:.3f} kg)")
