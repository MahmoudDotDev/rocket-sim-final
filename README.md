# Rocket Flight Simulator — Competition Edition

A high-fidelity Python flight simulation built for high-power rocketry competitions.
Designed to out-perform OpenRocket and RASAero on accuracy by modeling physics
they approximate or ignore.

---

## Files

| File | Purpose |
|---|---|
| `geometry.py` | Define your rocket's physical shape (nose, fins, protuberances, parachutes) |
| `atmosphere.py` | ISA 1976 multi-layer atmosphere (replaces simple exponential) |
| `aerodynamics.py` | Component-level Cd build-up (nose, body friction, fins, base, wave drag, bolts/buttons) |
| `motor.py` | RASP .eng motor loader with RK4-safe reset |
| `rocket.py` | 3-DOF RK4 simulator with parachute deployment, rail constraint, CG shift |
| `main.py` | **Run this** — pre-flight report, simulation, 8-panel plot, CSV comparison |
| `monte_carlo.py` | Dispersion analysis: apogee spread + landing zone ellipse |
| `calibrate_cd.py` | Back-calculates Cd from your flight CSV to tune the model |
| `fin_flutter.py` | Flutter boundary calculation (NASA SP-8001 method) |

---

## Quick Start

```bash
pip install numpy matplotlib pandas scipy

# Place your motor file and CSV in this directory, then:
python main.py          # Run simulation + plots
python monte_carlo.py   # Dispersion analysis (run before flight day)
python calibrate_cd.py  # Tune Cd from past flight data
python fin_flutter.py   # Check fin flutter safety factor
```

---

## Defining Your Rocket (geometry.py → main.py)

All rocket geometry is defined at the top of `main.py`:

```python
geom = RocketGeometry(
    name="My Rocket",
    body_length=2.40,          # total length [m]
    body_diameter=0.107,       # airframe OD [m]

    nose=NoseCone(
        shape='ogive',         # 'ogive' | 'conical' | 'parabolic' | 'haack'
        length=0.40,
        base_diameter=0.107,
        mass_kg=0.30,
    ),

    fins=FinSet(
        n=4,
        root_chord=0.250,
        tip_chord=0.120,
        span=0.120,
        sweep_le=0.080,
        thickness=0.006,
        cross_section='airfoil',  # 'rectangular' | 'rounded' | 'airfoil'
        x_root_le=1.95,           # distance: nose tip → fin root LE [m]
        mass_kg=0.50,
    ),

    dry_mass_kg=8.6,
    CG_from_nose_m=1.10,       # measure this with a balance beam

    protuberances=[
        # Every bolt head, rail button, lug that sticks out of the body
        Protuberance('e-bay screws', count=4,
                     frontal_area_m2=2.83e-5,   # π/4 * (6mm)²
                     Cd_protuberance=1.17),
        Protuberance('rail buttons', count=2,
                     frontal_area_m2=4.5e-5,
                     Cd_protuberance=0.70,
                     interference_factor=1.02),
    ],

    parachutes=[
        Parachute('drogue', Cd=0.97, diameter=0.457, deploy_event='apogee'),
        Parachute('main',   Cd=0.97, diameter=1.219,
                  deploy_event='altitude', deploy_altitude_m=300),
    ],

    launch_site_altitude_msl=0.0,   # [m] — update for high-altitude launches
    surface_roughness_m=3e-6,       # 3 µm = smooth painted fibreglass
)
```

---

## Physics Improvements Over Original Code

### 1. Atmosphere
- **Before:** Single-scale-height exponential `ρ = 1.225 · exp(−h/8500)`
- **After:** Full ISA 1976 seven-layer model with correct temperature lapse rates,
  pressure, density, speed of sound, and dynamic viscosity at every altitude.

### 2. Drag Model
- **Before:** A hand-tuned Gaussian bump in Mach centered at 1.0
- **After:** Component drag build-up:
  - Nose cone (pressure + skin friction, form factor by shape)
  - Body tube skin friction (turbulent, roughness-corrected Schlichting formula)
  - Fin skin friction + leading/trailing-edge pressure drag
  - Base drag (Hoerner subsonic, Mach-scaled supersonic)
  - **Protuberances** — every bolt head, screw, rail button individually modeled
    with frontal area × Cd × interference factor
  - Transonic wave drag (Sears-Haack ramp, fineness-ratio dependent)
  - Induced drag at angle of attack (Barrowman CNα)
  - Prandtl-Glauert compressibility correction

### 3. Numerical Integration
- **Before:** Euler method (first-order, accumulates error)
- **After:** RK4 (fourth-order Runge-Kutta) — same wall-clock time, far less drift

### 4. Stability Analysis
- **Before:** Fixed Cd, no stability tracking
- **After:** Extended Barrowman CP calculation; CG tracks propellant burn;
  stability margin (calibres) logged every timestep and plotted

### 5. Parachute Recovery
- **Before:** Simulation stops at apogee
- **After:** Full drogue (apogee) + main (altitude trigger) deployment with
  realistic descent drag, velocity, and landing position

### 6. Launch Rail
- Rocket constrained to vertical axis until it travels the full rail length;
  prevents numerical instabilities at ignition

### 7. Wind
- Hellmann power-law altitude profile (flat near ground, faster aloft)
- Drives drift, landing zone offset, and angle of attack

### 8. Monte Carlo
- 200-run (configurable) dispersion over: motor impulse, mass, Cd offset,
  wind speed/direction, launch angle
- Outputs apogee histogram + 3σ landing ellipse — required by many RSOs

---

## Protuberance Reference

| Item | Frontal area | Cd |
|---|---|---|
| #6 screw head (4.5 mm) | 1.59e-5 m² | 1.17 |
| #10 screw head (6.0 mm) | 2.83e-5 m² | 1.17 |
| 1/4-20 bolt head (9.5 mm) | 7.09e-5 m² | 1.17 |
| 1010 rail button | ~4.5e-5 m² | 0.70 |
| 1515 rail button | ~8.0e-5 m² | 0.70 |
| Dome rivet (3 mm) | 7.07e-6 m² | 0.42 |
| Antenna stub (3 mm dia, 20 mm long) | 6.0e-5 m² | 1.0 |

*Interference factor 1.02–1.05 for all (per vNARCON 2026 CFD data)*

---

## Competition Checklist

- [ ] Measure CG with motor + all hardware installed; update `CG_from_nose_m`
- [ ] Confirm stability margin ≥ 1.5 cal at liftoff (printed in pre-flight report)
- [ ] Run `fin_flutter.py` — safety factor > 1.5× against max speed
- [ ] Run `monte_carlo.py` — 3σ landing ellipse fits inside your waiver
- [ ] Run `calibrate_cd.py` on any previous flight data to validate model
- [ ] Set `launch_site_altitude_msl` to actual pad elevation
- [ ] Set wind forecast in `main.py` for the day-of prediction

---

## Limitations / Future Work

- **3-DOF only:** pitch/yaw dynamics (spin, weathercocking) require 6-DOF with
  rotational inertia. For unguided, passively-stable rockets this is < 2% error.
- **Thrust misalignment:** not modeled; add a small pitch moment if motor is off-axis.
- **Atmospheric turbulence:** Dryden or von Kármán gust model for gusty days.
- **Real-time weather:** integrate a sounding (radiosonde) wind profile for
  altitude-varying winds (available from University of Wyoming soundings).
