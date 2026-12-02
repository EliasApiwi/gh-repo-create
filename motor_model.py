"""Electromechanical model of a 3-phase squirrel-cage induction motor
driving an industrial conveyor through a VFD.

The model couples three physical domains:

* electrical - the classic per-phase equivalent circuit of an induction
  machine with a variable supply frequency (VFD) and voltage (V/f law).
  Stator and rotor reactances scale with frequency, so the torque-speed
  curve, the magnetising current and the locked-rotor inrush current all
  follow the real machine rather than a hand-tuned lookup.
* mechanical - a rigid rotor with inertia ``J``, viscous friction ``B``,
  stiction and the conveyor load torque ``T_L`` integrated with
  ``J dw/dt = T_e - T_L - B w``.
* thermal - a first-order winding heating/cooling model
  ``C dT/dt = P_loss - (T - T_amb) / R_th`` with a speed dependent
  thermal resistance (a TEFC motor is cooled by its own shaft fan, so it
  runs hotter when the shaft is stationary).

All quantities are SI unless stated otherwise (V, A, N*m, rad/s, K, W).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

SQRT3 = math.sqrt(3.0)


@dataclass(frozen=True)
class MotorSpec:
    """Nameplate data and equivalent-circuit / thermal parameters.

    The circuit constants are a least-squares fit of the standard
    per-phase model to the nameplate points of a 7.5 kW, 400 V, 4-pole
    TEFC machine: full-load 14.4 A at 0.86 PF and 1450 r/min, 6.5 x FLC
    locked-rotor current, 1.75 x T_N locked-rotor torque.
    """

    rated_power_w: float = 7500.0
    rated_voltage_v: float = 400.0
    rated_frequency_hz: float = 50.0
    poles: int = 4
    rated_speed_rpm: float = 1450.0
    rated_current_a: float = 14.4
    rated_power_factor: float = 0.86
    insulation_class_limit_c: float = 155.0

    # per-phase equivalent circuit, stator referred (ohm)
    r1_ohm: float = 1.1773
    x1_ohm: float = 1.1639
    r2_ohm: float = 0.5393
    x2_ohm: float = 0.6453
    xm_ohm: float = 37.15

    # mechanics
    inertia_kgm2: float = 0.25
    viscous_friction_nms: float = 0.012
    static_friction_nm: float = 0.9

    # thermal (first order, fan cooled)
    thermal_capacity_j_per_k: float = 22000.0
    thermal_resistance_k_per_w: float = 0.047
    standstill_thermal_penalty: float = 1.7
    ambient_c: float = 40.0

    @property
    def synchronous_rpm(self) -> float:
        return 120.0 * self.rated_frequency_hz / self.poles

    @property
    def rated_torque_nm(self) -> float:
        return self.rated_power_w / (2.0 * math.pi * self.rated_speed_rpm / 60.0)

    @property
    def rated_slip(self) -> float:
        return (self.synchronous_rpm - self.rated_speed_rpm) / self.synchronous_rpm

    @property
    def rated_omega_rad_s(self) -> float:
        return 2.0 * math.pi * self.rated_speed_rpm / 60.0

    @property
    def pole_pairs(self) -> int:
        return self.poles // 2


@dataclass(frozen=True)
class ElectricalState:
    """Quasi-steady electrical + electromagnetic solution at one instant."""

    f_hz: float
    v_line_v: float
    v_phase_v: float
    slip: float
    torque_nm: float
    current_a: float
    currents_a: tuple[float, float, float]
    power_factor: float
    power_in_w: float
    power_out_w: float
    losses_w: float
    synchronous_rpm: float
    rpm: float


@dataclass
class InductionMotor:
    """Stateful induction motor: rotor speed, winding temperature and shaft."""

    spec: MotorSpec = field(default_factory=MotorSpec)
    omega_rad_s: float = 0.0
    angle_rad: float = 0.0
    winding_temp_c: float = 40.0
    energy_kwh: float = 0.0
    _max_substep_s: float = field(default=0.005, repr=False)

    def __post_init__(self) -> None:
        self.winding_temp_c = max(self.winding_temp_c, self.spec.ambient_c)

    # ------------------------------------------------------------------ setup
    def reset(self, keep_thermal: bool = False) -> None:
        self.omega_rad_s = 0.0
        self.angle_rad = 0.0
        self.energy_kwh = 0.0
        if not keep_thermal:
            self.winding_temp_c = self.spec.ambient_c

    @property
    def rpm(self) -> float:
        return self.omega_rad_s * 60.0 / (2.0 * math.pi)

    # ------------------------------------------------------------- electrical
    def solve(self, f_hz: float, v_line_v: float) -> ElectricalState:
        """Solve the equivalent circuit for the present rotor speed."""
        s = self.spec
        self.omega_rad_s = max(self.omega_rad_s, 0.0)
        if f_hz < 0.2 or v_line_v < 1.0:
            return ElectricalState(
                f_hz=f_hz, v_line_v=v_line_v, v_phase_v=0.0, slip=1.0,
                torque_nm=0.0, current_a=0.0, currents_a=(0.0, 0.0, 0.0),
                power_factor=0.0, power_in_w=0.0, power_out_w=0.0,
                losses_w=0.0, synchronous_rpm=0.0, rpm=self.rpm,
            )

        omega_s = 2.0 * math.pi * f_hz / s.pole_pairs
        slip = (omega_s - self.omega_rad_s) / omega_s
        slip = min(max(slip, -0.5), 1.0)
        if abs(slip) < 1e-4:
            slip = 1e-4 if slip >= 0 else -1e-4

        k = f_hz / s.rated_frequency_hz
        x1, x2, xm = s.x1_ohm * k, s.x2_ohm * k, s.xm_ohm * k
        rotor = complex(s.r2_ohm / slip, x2)
        shunt = 1j * xm * rotor / (1j * xm + rotor)
        z_total = complex(s.r1_ohm, x1) + shunt
        v_phase = v_line_v / SQRT3
        i1 = v_phase / z_total
        i2 = i1 * 1j * xm / (1j * xm + rotor)

        current = abs(i1)
        torque = 3.0 * abs(i2) ** 2 * s.r2_ohm / (slip * omega_s)
        apparent = 3.0 * v_phase * abs(i1)
        power_in = 3.0 * (v_phase * i1.conjugate()).real
        power_out = torque * self.omega_rad_s
        pf = power_in / apparent if apparent > 1e-9 else 0.0

        phase = self.angle_rad
        peak = current * math.sqrt(2.0)
        currents = tuple(
            peak * math.cos(phase - 2.0 * math.pi * n / 3.0) for n in range(3)
        )

        return ElectricalState(
            f_hz=f_hz,
            v_line_v=v_line_v,
            v_phase_v=v_phase,
            slip=slip,
            torque_nm=torque,
            current_a=current,
            currents_a=currents,
            power_factor=max(-1.0, min(1.0, pf)),
            power_in_w=power_in,
            power_out_w=power_out,
            losses_w=max(0.0, power_in - power_out),
            synchronous_rpm=120.0 * f_hz / s.poles,
            rpm=self.rpm,
        )

    # ------------------------------------------------------------------- step
    def step(
        self, dt: float, f_hz: float, v_line_v: float, load_torque_nm: float
    ) -> ElectricalState:
        """Advance the rotor and the thermal state by ``dt`` seconds."""
        s = self.spec
        n = max(1, math.ceil(dt / self._max_substep_s))
        h = dt / n
        state = self.solve(f_hz, v_line_v)
        inertia = s.inertia_kgm2
        w_rated = s.rated_omega_rad_s

        for _ in range(n):
            state = self.solve(f_hz, v_line_v)
            w = self.omega_rad_s
            friction = s.static_friction_nm if w > 1e-6 else 0.0
            net = state.torque_nm - load_torque_nm - friction - s.viscous_friction_nms * w
            if w <= 1e-6 and net <= 0.0:
                self.omega_rad_s = 0.0
            else:
                self.omega_rad_s = max(0.0, w + net / inertia * h)
            self.angle_rad = (self.angle_rad + self.omega_rad_s * h) % (2.0 * math.pi)

            r_eff = s.thermal_resistance_k_per_w * (
                1.0
                + (s.standstill_thermal_penalty - 1.0)
                * (1.0 - min(1.0, self.omega_rad_s / w_rated))
            )
            cooling = (self.winding_temp_c - s.ambient_c) / r_eff
            rise = (state.losses_w - cooling) / s.thermal_capacity_j_per_k
            self.winding_temp_c = max(s.ambient_c, self.winding_temp_c + rise * h)
            self.energy_kwh += max(0.0, state.power_in_w) * h / 3.6e6

        return self.solve(f_hz, v_line_v)

    # ---------------------------------------------------------------- monitor
    @property
    def thermal_margin_k(self) -> float:
        return self.spec.insulation_class_limit_c - self.winding_temp_c


@dataclass
class ConveyorLoad:
    """Belt conveyor torque: stiction, Coulomb friction and a load factor."""

    spec: MotorSpec = field(default_factory=MotorSpec)
    base_load_ratio: float = 0.55
    stiction_ratio: float = 0.15
    speed_term_ratio: float = 0.25

    def torque(self, omega_rad_s: float, disturbance_pct: float = 0.0) -> float:
        s = self.spec
        t_rated = s.rated_torque_nm
        speed_ratio = min(1.0, max(0.0, omega_rad_s / s.rated_omega_rad_s))
        material = self.base_load_ratio * t_rated * (1.0 + disturbance_pct / 100.0)
        friction = self.speed_term_ratio * t_rated * speed_ratio
        stiction = self.stiction_ratio * t_rated if omega_rad_s <= 1e-6 else 0.0
        return material + friction + stiction
