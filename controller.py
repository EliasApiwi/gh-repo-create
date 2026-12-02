"""Industrial drive control layer for the conveyor motor.

Three cooperating blocks, all discrete-time at the SCADA scan rate:

``PIDController``
    Parallel-form PID in Hz of frequency trim, with clamping (integral
    desaturation) anti-windup, derivative-on-measurement and a first-order
    low-pass filter on the derivative branch.

``VfdProfile``
    Variable frequency drive characteristics: linear acceleration and
    deceleration ramps, the V/f voltage law with low-speed IR boost and
    field weakening above base speed.

``SafetyInterlock`` / ``DriveController``
    The trip matrix (E-Stop, ANSI 49 thermal, ANSI 50 instantaneous and
    ANSI 51 inverse-time overcurrent, ANSI 46/47 phase loss, conveyor jam)
    plus the STARTING / RUNNING / STOPPING / FAULT state machine that
    issues the frequency and voltage command to the motor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from motor_model import MotorSpec


class DriveState(str, Enum):
    STOPPED = "STOPPED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    FAULT = "FAULT"


class TripReason(str, Enum):
    ESTOP = "E-STOP actuated"
    THERMAL = "ANSI 49 thermal overload"
    OVERCURRENT = "ANSI 50 instantaneous overcurrent"
    OVERLOAD = "ANSI 51 inverse-time overcurrent"
    PHASE_LOSS = "ANSI 46/47 phase loss"
    JAM = "Conveyor jam"


class ControlMode(str, Enum):
    AUTO = "AUTO"
    MANUAL = "MANUAL"


@dataclass(frozen=True)
class PIDConfig:
    kp: float = 0.18
    ki: float = 0.055
    kd: float = 0.008
    out_min: float = -50.0
    out_max: float = 50.0
    integral_min: float = -50.0
    integral_max: float = 50.0
    deadband_rpm: float = 0.5
    derivative_filter: float = 10.0

    def terms(self, p: float, i: float, d: float) -> tuple[float, float, float]:
        return p, i, d


class PIDController:
    """Discrete PID with clamping anti-windup and filtered derivative."""

    def __init__(self, config: PIDConfig | None = None) -> None:
        self.config = config or PIDConfig()
        self.integral = 0.0
        self.terms: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._prev_measurement: float | None = None
        self._d_state = 0.0

    def reset(self, measurement: float | None = None) -> None:
        self.integral = 0.0
        self.terms = (0.0, 0.0, 0.0)
        self._prev_measurement = measurement
        self._d_state = 0.0

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        c = self.config
        if dt <= 0.0:
            return sum(self.terms)

        error = setpoint - measurement
        if abs(error) < c.deadband_rpm:
            error = 0.0
        p_term = c.kp * error

        if self._prev_measurement is None:
            self._prev_measurement = measurement
        d_raw = -(measurement - self._prev_measurement) / dt
        self._prev_measurement = measurement
        tau = c.kd / (c.kp * c.derivative_filter) if c.kp > 0.0 and c.kd > 0.0 else 0.0
        alpha = dt / (tau + dt) if tau > 0.0 else 1.0
        self._d_state += alpha * (d_raw - self._d_state)
        d_term = c.kd * self._d_state

        integral = self.integral + c.ki * error * dt
        output = p_term + integral + d_term
        if output > c.out_max:
            integral = c.out_max - p_term - d_term
        elif output < c.out_min:
            integral = c.out_min - p_term - d_term
        self.integral = min(max(integral, c.integral_min), c.integral_max)
        self.terms = (p_term, self.integral, d_term)
        return min(max(p_term + self.integral + d_term, c.out_min), c.out_max)


@dataclass(frozen=True)
class VfdProfile:
    """VFD electrical and timing characteristics."""

    f_base_hz: float = 50.0
    v_base_v: float = 400.0
    boost_v: float = 14.0
    min_f_hz: float = 0.5
    max_f_hz: float = 50.0
    accel_hz_s: float = 10.0
    decel_hz_s: float = 18.0

    def voltage(self, f_hz: float) -> float:
        """Linear V/f with low-speed IR boost, clamped at nameplate voltage."""
        if f_hz <= 0.0:
            return 0.0
        if f_hz >= self.f_base_hz:
            return self.v_base_v
        ratio = f_hz / self.f_base_hz
        return min(self.v_base_v, self.v_base_v * ratio + self.boost_v * (1.0 - ratio))


@dataclass(frozen=True)
class ProtectionConfig:
    thermal_trip_c: float = 130.0
    thermal_warn_c: float = 112.0
    overcurrent_instant_a: float = 46.0
    overcurrent_time_s: float = 0.25
    overcurrent_pickup_ratio: float = 1.15
    inverse_time_k_s: float = 2400.0
    phase_loss_imbalance: float = 0.35
    phase_loss_time_s: float = 0.6
    jam_speed_ratio: float = 0.25
    jam_time_s: float = 2.5
    jam_torque_ratio: float = 1.45
    overtorque_time_s: float = 3.0


@dataclass
class ControlOutput:
    state: DriveState
    f_ref_hz: float
    f_out_hz: float
    v_out_v: float
    pid_hz: float
    p_term_hz: float
    i_term_hz: float
    d_term_hz: float
    error_rpm: float
    saturated: bool
    trip: TripReason | None


class SafetyInterlock:
    """Latched trip matrix evaluating measured process values."""

    def __init__(
        self,
        config: ProtectionConfig | None = None,
        spec: MotorSpec | None = None,
    ) -> None:
        self.config = config or ProtectionConfig()
        self.spec = spec or MotorSpec()
        self.reset()

    def reset(self) -> None:
        self.latched: TripReason | None = None
        self.inverse_time_accum: float = 0.0
        self.phase_loss_timer: float = 0.0
        self.jam_timer: float = 0.0
        self.overtorque_timer: float = 0.0
        self.overcurrent_timer: float = 0.0

    def trip(self, reason: TripReason) -> None:
        if self.latched is None:
            self.latched = reason

    def evaluate(
        self,
        *,
        dt: float,
        running: bool,
        current_a: float,
        phase_currents: tuple[float, float, float],
        winding_temp_c: float,
        rpm: float,
        setpoint_rpm: float,
        load_torque_nm: float,
    ) -> TripReason | None:
        c = self.config
        if self.latched is not None:
            return self.latched

        rated_i = self.spec.rated_current_a
        if winding_temp_c >= c.thermal_trip_c:
            self.trip(TripReason.THERMAL)

        if running:
            if current_a >= c.overcurrent_instant_a:
                self.overcurrent_timer += dt
                if self.overcurrent_timer >= c.overcurrent_time_s:
                    self.trip(TripReason.OVERCURRENT)
            else:
                self.overcurrent_timer = max(0.0, self.overcurrent_timer - dt)

            pickup = c.overcurrent_pickup_ratio * rated_i
            if current_a > pickup:
                ratio = current_a / pickup
                t_trip = c.inverse_time_k_s / max(ratio**2 - 1.0, 0.02)
                self.inverse_time_accum += dt / t_trip
                if self.inverse_time_accum >= 1.0:
                    self.trip(TripReason.OVERLOAD)
            else:
                self.inverse_time_accum = max(0.0, self.inverse_time_accum - dt / 240.0)

        mean = sum(phase_currents) / 3.0
        if running and mean > 0.15 * rated_i:
            imbalance = max(abs(i - mean) for i in phase_currents) / mean
            self.phase_loss_timer = max(
                0.0,
                self.phase_loss_timer
                + (dt if imbalance > c.phase_loss_imbalance else -2.0 * dt),
            )
        else:
            self.phase_loss_timer = 0.0
        if self.phase_loss_timer >= c.phase_loss_time_s:
            self.trip(TripReason.PHASE_LOSS)

        if running and setpoint_rpm > 50.0:
            stalled = rpm < c.jam_speed_ratio * setpoint_rpm
            overloaded = load_torque_nm > c.jam_torque_ratio * self.spec.rated_torque_nm
            self.jam_timer = max(0.0, self.jam_timer + (dt if stalled else -dt))
            self.overtorque_timer = max(
                0.0, self.overtorque_timer + (dt if overloaded else -dt)
            )
            if self.jam_timer >= c.jam_time_s or self.overtorque_timer >= c.overtorque_time_s:
                self.trip(TripReason.JAM)
        else:
            self.jam_timer = 0.0
            self.overtorque_timer = 0.0

        return self.latched


class DriveController:
    """VFD + protection state machine closing the loop around the motor."""

    def __init__(
        self,
        spec: MotorSpec | None = None,
        profile: VfdProfile | None = None,
        pid: PIDConfig | None = None,
        protection: ProtectionConfig | None = None,
    ) -> None:
        self.spec = spec or MotorSpec()
        self.profile = profile or VfdProfile()
        self.pid_config = pid or PIDConfig()
        self.pid = PIDController(self.pid_config)
        self.interlock = SafetyInterlock(protection, self.spec)
        self.state = DriveState.STOPPED
        self.mode = ControlMode.AUTO
        self.setpoint_rpm = 1200.0
        self.f_out_hz = 0.0
        self.e_stop = False
        self._last_error = 0.0
        self._saturated = False

    # ------------------------------------------------------------- commands
    @property
    def trip(self) -> TripReason | None:
        return self.interlock.latched

    @property
    def ready(self) -> bool:
        return self.interlock.latched is None and not self.e_stop

    def frequency_for_rpm(self, rpm: float) -> float:
        return max(0.0, rpm * self.spec.poles / 120.0)

    def rpm_for_frequency(self, f_hz: float) -> float:
        return f_hz * 120.0 / self.spec.poles

    def start(self) -> None:
        if not self.ready or self.state in (DriveState.RUNNING, DriveState.STARTING):
            return
        self.state = DriveState.STARTING
        self.pid.reset()

    def stop(self) -> None:
        if self.state in (DriveState.RUNNING, DriveState.STARTING):
            self.state = DriveState.STOPPING

    def emergency_stop(self) -> None:
        self.e_stop = True
        self.interlock.trip(TripReason.ESTOP)
        self.state = DriveState.FAULT
        self.f_out_hz = 0.0

    def reset_faults(self) -> None:
        if self.e_stop:
            return
        if self.interlock.latched is not None:
            self.interlock.reset()
            self.state = DriveState.STOPPED
            self.f_out_hz = 0.0
            self.pid.reset()

    def set_mode(self, mode: ControlMode) -> None:
        if mode != self.mode:
            self.pid.reset()
            self.mode = mode

    # ---------------------------------------------------------------- update
    def update(
        self,
        dt: float,
        *,
        rpm: float,
        current_a: float,
        phase_currents: tuple[float, float, float],
        winding_temp_c: float,
        load_torque_nm: float,
    ) -> ControlOutput:
        p = self.profile
        if self.state == DriveState.FAULT or self.e_stop:
            self.f_out_hz = 0.0
            return self._output(0.0, 0.0, 0.0, 0.0, 0.0, rpm)

        running = self.state in (DriveState.RUNNING, DriveState.STARTING)

        trim = 0.0
        p_term = i_term = d_term = 0.0
        if self.mode == ControlMode.AUTO and running:
            trim = self.pid.update(self.setpoint_rpm, rpm, dt)
            p_term, i_term, d_term = self.pid.terms
            self._last_error = self.setpoint_rpm - rpm
        elif not running:
            self.pid.reset(rpm)
            self._last_error = 0.0

        f_reference = self.frequency_for_rpm(self.setpoint_rpm) if self.state in (
            DriveState.RUNNING,
            DriveState.STARTING,
        ) else 0.0
        raw_target = f_reference + trim if running else 0.0
        target = min(max(raw_target, 0.0), p.max_f_hz)
        if running and abs(target - raw_target) > 1e-9:
            self.pid.integral = min(
                max(
                    self.pid.integral + (target - raw_target),
                    self.pid_config.integral_min,
                ),
                self.pid_config.integral_max,
            )
            p_term, i_term, d_term = self.pid.terms
            trim = p_term + self.pid.integral + d_term

        rate = p.accel_hz_s if target > self.f_out_hz else p.decel_hz_s
        delta = target - self.f_out_hz
        self.f_out_hz += math.copysign(min(abs(delta), rate * dt), delta)
        if self.f_out_hz < 1e-3:
            self.f_out_hz = 0.0

        self._saturated = running and (
            self.f_out_hz >= p.max_f_hz - 1e-6 or abs(trim) >= self.pid_config.out_max - 1e-6
        )

        if self.state == DriveState.STARTING and rpm >= 0.97 * self.setpoint_rpm and self.setpoint_rpm > 50.0:
            self.state = DriveState.RUNNING
        elif self.state == DriveState.STOPPING and self.f_out_hz <= p.min_f_hz and rpm < 30.0:
            self.state = DriveState.STOPPED
            self.f_out_hz = 0.0

        trip = self.interlock.evaluate(
            dt=dt,
            running=running and self.f_out_hz > 0.0,
            current_a=current_a,
            phase_currents=phase_currents,
            winding_temp_c=winding_temp_c,
            rpm=rpm,
            setpoint_rpm=self.setpoint_rpm if running else 0.0,
            load_torque_nm=load_torque_nm,
        )
        if trip is not None:
            self.state = DriveState.FAULT
            self.f_out_hz = 0.0
            return self._output(0.0, trim, p_term, i_term, d_term, rpm)

        return self._output(target, trim, p_term, i_term, d_term, rpm)

    def _output(
        self,
        f_ref: float,
        trim: float,
        p_term: float,
        i_term: float,
        d_term: float,
        rpm: float,
    ) -> ControlOutput:
        return ControlOutput(
            state=self.state,
            f_ref_hz=f_ref,
            f_out_hz=self.f_out_hz,
            v_out_v=self.profile.voltage(self.f_out_hz),
            pid_hz=trim,
            p_term_hz=p_term,
            i_term_hz=i_term,
            d_term_hz=d_term,
            error_rpm=self.setpoint_rpm - rpm,
            saturated=self._saturated,
            trip=self.interlock.latched,
        )
