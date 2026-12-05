# Industrial Motor + Conveyor Drive Simulator

![CI](https://github.com/iliasskjaja/industrial-motor-conveyor-drive-simulator/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Engineering-grade simulation of a **400 V, 50 Hz, 7.5 kW, 4-pole squirrel-cage
induction motor** driving an industrial conveyor through a **variable frequency
drive (VFD)**, with closed-loop PID speed control, a first-order winding thermal
model and a latched protection matrix (E-Stop, ANSI 49, ANSI 50/51, ANSI 46/47,
conveyor jam). The whole plant runs in a dark-mode SCADA/HMI for operator
training and control-loop studies.

The electrical behaviour is not a lookup table: stator, rotor and magnetising
reactances scale with supply frequency, so inrush current, pull-out torque,
power factor, slip and the V/f operating point all follow the real machine.

---

## 1. Features

| Area | Implemented |
|---|---|
| Machine model | Per-phase equivalent circuit (stator, rotor, magnetising branch), slip-dependent torque, frequency-dependent reactances, V/f voltage law with IR boost and field weakening |
| Mechanics | Rotor inertia `J`, viscous friction `B`, stiction, conveyor load torque with stiction + speed term + material disturbance |
| Thermal | First-order winding model with speed-dependent cooling (TEFC fan), `130 °C` trip, `112 °C` warning |
| Drive | Linear acceleration/deceleration ramps, V/f voltage, frequency reference from rpm setpoint, current indication |
| Control | Discrete PID with clamping anti-windup, filtered derivative-on-measurement, dead band; AUTO (closed loop) and MANUAL (open loop V/f) modes |
| Protection | E-Stop latch, ANSI 49 thermal, ANSI 50 instantaneous overcurrent (definite time), ANSI 51 inverse-time overcurrent, ANSI 46/47 phase loss, jam/over-torque — all latched |
| HMI | Live gauges, alarm annunciator, three synchronised trend panels, event log, telemetry table, PID/ramp tuning, time acceleration 1x/5x/20x, phase-loss injection |

---

## 2. Repository layout

```
.
├── app.py                    # Streamlit SCADA/HMI (operator desk, trends, alarms)
├── motor_model.py            # InductionMotor + ConveyorLoad (electrical, mechanical, thermal)
├── controller.py             # PIDController, VfdProfile, SafetyInterlock, DriveController
├── requirements.txt
├── .streamlit/config.toml    # dark industrial theme
└── tests/
    └── test_simulation.py    # 38 model, control, protection and HMI tests
```

---

## 3. System architecture

```mermaid
flowchart LR
    OP["Operator HMI<br/>Streamlit"] -->|"start / stop / e-stop / reset<br/>setpoint rpm, Kp Ki Kd"| DC
    subgraph DRIVE["DriveController (controller.py)"]
        DC["State machine<br/>STOPPED / STARTING / RUNNING<br/>STOPPING / FAULT"] --> PID["PID trim<br/>u(t) in Hz"]
        PID --> VF["V/f generator + ramp<br/>accel 10 Hz/s, decel 18 Hz/s"]
        VF --> PROT["SafetyInterlock<br/>49 / 50 / 51 / 46-47 / jam"]
    end
    VF -->|"f, V"| M
    subgraph PLANT["Plant (motor_model.py)"]
        M["InductionMotor<br/>equivalent circuit + inertia<br/>+ winding thermal"] --> L["ConveyorLoad<br/>T_L = f(speed, disturbance)"]
    end
    M -->|"rpm, I, cos phi, T_w"| PROT
    PROT -->|"trip"| DC
    M -->|"telemetry"| OP
```

### 3.1 Single-line diagram (400 V MCC)

```
 400 V / 50 Hz, 3-phase, 50 Hz, TN-S
 │
 ├── MCCB Q1  3P 32 A, Icu 25 kA, curve C
 │
 ├── Contactor KM1  3P 18 A AC-3   (energised by VFD run relay)
 │
 ├── Thermal relay F1  (backup, class 10, set 1.15 x FLC = 16.6 A)
 │        │
 │        ├── CT 100/5 A ──► ANSI 50/51/46 (VFD internal + this simulator)
 │        │
 │        └── VFD  U V W  ──►  M1  7.5 kW / 400 V / 50 Hz / 4-pole
 │                                  1450 r/min, 14.4 A, cos phi 0.86
 │
 ├── 24 V DC control:  S0 E-Stop (NC, latching, twist release)
 │                     S1 Start (NO)   S2 Stop (NC)   S3 Fault reset (NO)
 └── PE bonding, motor frame to earth bar, shielded motor cable glanded both ends
```

### 3.2 E-Stop / safety interlock

```mermaid
flowchart LR
    ES["S0 E-Stop<br/>NC contact, twist release"] --> RLY["Safety relay K1<br/>(dual channel)"]
    RLY -->|"channel 1"| KM1["KM1 contactor coil"]
    RLY -->|"channel 2"| VFD["VFD STO / enable"]
    RLY -->|"aux 13-14"| PLC["PLC DI2 (e-stop feedback)"]
    KM1 --> MOT["Motor M1"]
    VFD --> MOT
```

The simulator models the same logic in software: `emergency_stop()` latches
`TripReason.ESTOP`, forces the frequency command to `0 Hz` (STO), and refuses
`reset_faults()` until the E-Stop is released.

---

## 4. Model equations

### 4.1 Per-phase equivalent circuit

Line voltage `V_L = 400 V`, star equivalent, phase voltage
`V_ph = V_L / √3 = 230.9 V`. Circuit constants (fitted to the nameplate):

| Parameter | Value |
|---|---|
| Stator resistance `R1` | 1.1773 Ω |
| Stator leakage reactance `X1` | 1.1639 Ω (at 50 Hz) |
| Rotor resistance referred `R2'` | 0.5393 Ω |
| Rotor leakage reactance `X2'` | 0.6453 Ω |
| Magnetising reactance `Xm` | 37.15 Ω |

Reactances scale with frequency (`X(f) = X50 · f / 50`). At slip `s` and
synchronous speed `ωs = 2πf / p` (`p = 2` pole pairs):

```
Z2(s) = R2'/s + jX2'
Zp    = jXm · Z2 / (jXm + Z2)
Ztot  = R1 + jX1 + Zp
I1    = V_ph / Ztot                          [A rms, per phase]
I2    = I1 · jXm / (jXm + Z2)                [A rms, rotor branch]
T_e   = 3 · |I2|² · R2' / (s · ωs)           [N·m]
P_in  = 3 · Re(V_ph · I1*)                   [W]
cosφ  = P_in / (3 · V_ph · |I1|)
s     = (ωs − ωr) / ωs
```

Steady-state points produced by these constants:

| Operating point | Current | cos φ | Torque | Note |
|---|---|---|---|---|
| No load (1499 r/min) | 6.02 A (0.42 × FLC) | 0.08 | 1.2 N·m | magnetising current only |
| Full load (1450 r/min) | 14.25 A (0.99 × FLC) | 0.888 | 51.2 N·m | η ≈ 0.855 |
| Locked rotor (DOL) | 93.2 A (6.47 × FLC) | 0.685 | 86.4 N·m (1.75 × T_N) | inrush if started DOL |

### 4.2 Mechanical

```
J · dω/dt = T_e − T_L − B·ω − T_f·sign(ω)
```

`J = 0.25 kg·m²` (motor + reflected conveyor), `B = 0.012 N·m·s/rad`,
`T_f = 0.9 N·m` stiction. Stiction holds the shaft at standstill while
`T_e ≤ T_L + T_f`.

Conveyor load:

```
T_L = 0.55·T_N·(1 + disturbance/100) + 0.25·T_N·(ω/ω_rated) + 0.15·T_N·[ω = 0]
```

so the base conveyor is a part-loaded machine at `0.80 × T_N` and the
disturbance slider (0–150 %) injects material load.

### 4.3 Thermal (winding)

```
C_th · dT_w/dt = P_loss − (T_w − T_amb) / R_th(ω)
P_loss = P_in − T_e·ωr
R_th(ω) = R_th · [1 + (k − 1)·(1 − ω/ω_rated)],  k = 1.7
```

`C_th = 22 000 J/K`, `R_th = 0.047 K/W` → thermal time constant
`τ = R·C = 1034 s ≈ 17 min`, full-load steady rise `≈ 55 K` above the
`40 °C` ambient. The `k` factor models the TEFC shaft fan: a stopped motor
cools 1.7 times worse.

### 4.4 VFD voltage law

```
V(f) = V_base · f/f_base + V_boost·(1 − f/f_base)   for f < f_base
V(f) = V_base                                        for f ≥ f_base
```

`V_base = 400 V`, `f_base = 50 Hz`, `V_boost = 14 V` (IR compensation).
The frequency reference from the operator setpoint:

```
f_ref = n_setpoint · poles / 120        [Hz]      (4 poles → 1200 rpm = 40 Hz)
```

Ramp: frequency command moves toward its target at `10 Hz/s` up and
`18 Hz/s` down (both adjustable in the HMI).

### 4.5 PID controller

Parallel form, sampled every `dt = 20 ms`, output in Hz of frequency trim:

```
e(t)  = n_setpoint − n_measured              (dead band 0.5 rpm)
P     = Kp · e
I     = ∫ Ki · e dt                          (clamped integrator)
D     = Kd · d(−n_measured)/dt               (first-order filtered, N = 10)
u     = clamp(P + I + D, −50 Hz, +50 Hz)
f_cmd = clamp(f_ref + u, 0, 50 Hz)
```

Anti-windup is **clamping with back-calculation**: whenever the output or the
frequency command saturates, the integrator is rewritten as
`I = limit − P − D`, and the actuator clamp is fed back into the integrator so
the loop leaves saturation without overshoot.

Defaults: `Kp = 0.18 Hz/rpm`, `Ki = 0.055 Hz/(rpm·s)`, `Kd = 0.008 Hz·s/rpm`.

```mermaid
flowchart LR
    SP["n_setpoint<br/>rpm"] --> SUM(("Σ"))
    SUM -->|"e"| PID["PID<br/>Kp, Ki, Kd"]
    PID -->|"u(t) Hz"| LIM["sum + clamp<br/>0...50 Hz"]
    LIM --> RAMP["accel/decel<br/>ramp"] --> VF["V/f law"] --> M["G_p(s)<br/>motor + conveyor"]
    M -->|"n_measured"| SUM
```

---

## 5. Protection matrix

All elements are latched; a trip forces `f = 0`, opens the run relay and
requires a reset (and, for E-Stop, a physical release).

| ANSI | Function | Setting | Time behaviour |
|---|---|---|---|
| — | E-Stop | NC contact | immediate, manual release required |
| 49 | Thermal overload (winding) | trip 130 °C, warn 112 °C | first-order thermal model, τ ≈ 17 min |
| 50 | Instantaneous overcurrent | 46 A (3.2 × FLC) | definite time 0.25 s |
| 51 | Inverse-time overcurrent | pickup 1.15 × FLC (16.6 A) | `t = K / ((I/Is)² − 1)`, `K = 2400 s` (backup to 49) |
| 46/47 | Phase loss / imbalance | > 35 % current imbalance | 0.6 s |
| — | Jam / over-torque | speed < 25 % of setpoint, or `T_L > 1.45·T_N` | 2.5 s / 3 s |

Measured behaviour of the implementation:

| Scenario | Result |
|---|---|
| Normal start to 1400 rpm (AUTO) | peak 22.9 A (1.59 × FLC) at 0.79 s, settles at 1400.8 rpm |
| 1400 rpm, MANUAL (open loop) | 1360.8 rpm — 39.2 rpm of load droop |
| 1400 rpm, AUTO, +60 % load step | back to 1400 rpm, no trip |
| +110 % sustained overload | ANSI 49 trip after 3163 s at 130.0 °C |
| +140 % overload | jam trip after 3.0 s |
| Hard stall / locked rotor | ANSI 50 trip after 0.25 s |

---

## 6. PLC I/O allocation

The simulator mirrors the field wiring of the real installation.

| Tag | Type | Signal | Device | Range / logic |
|---|---|---|---|---|
| S0 | DI 0 | E-Stop healthy | Safety relay K1 aux | 1 = healthy, 0 = actuated |
| S1 | DI 1 | Start | Push button NO | rising edge |
| S2 | DI 2 | Stop | Push button NC | 0 = stop |
| S3 | DI 3 | Fault reset | Push button NO | rising edge |
| S4 | DI 4 | VFD ready | Drive relay | 1 = ready |
| S5 | DI 5 | VFD running | Drive relay | 1 = at speed |
| S6 | DI 6 | Thermal relay F1 | Aux contact | 1 = tripped |
| — | AI 0 | Motor winding temp | PT100 / PTC via transmitter | 4–20 mA = 0–200 °C |
| — | AI 1 | Line current | CT 100/5 A | 4–20 mA = 0–100 A |
| — | AI 2 | Speed feedback | VFD analogue out | 0–10 V = 0–1500 rpm |
| — | AI 3 | Conveyor load cell | Optional belt scale | 4–20 mA |
| — | AO 0 | Speed reference | VFD analogue in | 0–10 V = 0–50 Hz |
| KM1 | DO 0 | Run contactor | Contactor coil | 1 = run |
| — | DO 1 | Alarm beacon | 24 V lamp | 1 = fault |
| — | DO 2 | VFD enable (STO) | Drive terminal | 1 = enabled |

---

## 7. HMI

`streamlit run app.py` opens the operator station:

* **Control desk** — Start / Stop / E-Stop (with release) / Reset, AUTO-MANUAL
  selector, speed setpoint (0–1500 rpm), load disturbance (0–150 %).
* **Instrumentation** — six live gauges (rpm, line current, torque, winding
  temperature, power factor, VFD frequency) with green/amber/red bands.
* **Annunciator** — E-STOP, 49, 50, 51, 46/47, JAM, VFD READY.
* **Trends** — setpoint vs actual speed, three phase currents with winding
  temperature on a second axis, and the control effort `u(t)` with the VFD
  frequency.
* **Telemetry** — reference/output frequency, speed error, P/I/D terms, slip,
  input power, energy, load torque.
* **Tuning** — PID gains, ramp rates, time acceleration (1x/5x/20x) and a
  phase-loss injection for protection testing.

---

## 8. Setup

Requires Python 3.10+ (tested on 3.14 with Streamlit 1.67).

```bash
git clone https://github.com/iliasskjaja/industrial-motor-conveyor-drive-simulator.git
cd industrial-motor-conveyor-drive-simulator
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Run the tests with:

```bash
python3 -m pytest -q
```

---

## 9. Worked examples

**Start-up to 1400 rpm (AUTO).** The reference is `1400 · 4/120 = 46.67 Hz`.
The ramp reaches that in `46.67 / 10 = 4.7 s`; the motor follows with
`1.59 × FLC` peak current and settles at 1400.8 rpm once the PID adds the
`≈ 1.4 Hz` of frequency that covers the 2.8 % slip.

**Load droop, open loop.** In MANUAL the drive holds 46.67 Hz while the load
is `0.80 × T_N`; the machine settles at 1360.8 rpm, i.e. `39.2 rpm` of droop.
Switching to AUTO removes the droop by raising the frequency to `≈ 48 Hz`.

**Thermal overload.** At `+110 %` material load the current sits around
`1.4 × FLC`; copper loss roughly doubles, the winding climbs from 40 °C at
`≈ 0.047 K/W`, and the 49 element trips at 130 °C after 3163 s (52.7 min of
continuous overload).

**Inrush.** Started directly on line the machine draws `6.47 × FLC = 93 A`
at `1.75 × T_N`. Behind the VFD with a 10 Hz/s ramp the same start peaks at
22.9 A because the voltage rises with frequency.

---

## 10. PID tuning guide

The plant is a first-order-plus-dead-time system: motor and conveyor inertia
give a dominant time constant of `≈ 2–3 s`, and there is no transport delay.

1. Set `Ki = Kd = 0`, raise `Kp` until the speed step shows a small overshoot
   (`Kp ≈ 0.25–0.35 Hz/rpm` on this machine).
2. Back `Kp` off by 40 %, then raise `Ki` until the steady-state error
   disappears in 5–10 s (`Ki ≈ 0.05–0.08`). Higher `Ki` with the load-step
   slider at 60 % makes the integrator hunt.
3. Add `Kd ≈ 0.01` only if the speed overshoots on start; the derivative is
   filtered (`N = 10`) so it does not amplify current ripple.

Ziegler–Nichols (ultimate gain) equivalent for reference:
`Kp = 0.6·Ku`, `Ki = 2·Kp/Tu`, `Kd = Kp·Tu/8`.

---

## 11. Assumptions and limitations

* The electrical solution is **quasi-steady**: currents are computed from the
  steady-state equivalent circuit at each mechanical step, so switching
  transients, PWM ripple, saturation and space harmonics are not reproduced.
* The supply is balanced; phase loss is injected through the CT readings for
  protection testing rather than by an unbalanced source model.
* The thermal model is a single first-order body (no hot-spot or end-winding
  gradient); parameters correspond to a small TEFC frame.
* Mechanical model is a rigid rotor — no belt elasticity, gearbox backlash or
  torsional resonance.
* Protection thresholds are the simulator's configuration, not a specific
  relay datasheet.

---

## 12. License

MIT.
