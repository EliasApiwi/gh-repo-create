"""Simulation and protection tests for the conveyor drive simulator."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller import (
    ControlMode,
    DriveController,
    DriveState,
    PIDConfig,
    PIDController,
    ProtectionConfig,
    SafetyInterlock,
    TripReason,
    VfdProfile,
)
from motor_model import ConveyorLoad, InductionMotor, MotorSpec

SPEC = MotorSpec()
FLC = SPEC.rated_current_a


def advance(
    motor: InductionMotor,
    load: ConveyorLoad,
    drive: DriveController,
    seconds: float,
    *,
    dt: float = 0.01,
    disturbance: float = 0.0,
    phases: tuple[float, float, float] = (1.0, 1.0, 1.0),
):
    """Run the coupled plant + controller for ``seconds`` of simulated time."""
    state = motor.solve(drive.f_out_hz, drive.profile.voltage(drive.f_out_hz))
    trip_at = None
    for k in range(round(seconds / dt)):
        torque = load.torque(motor.omega_rad_s, disturbance)
        out = drive.update(
            dt,
            rpm=motor.rpm,
            current_a=state.current_a,
            phase_currents=tuple(state.current_a * p for p in phases),
            winding_temp_c=motor.winding_temp_c,
            load_torque_nm=torque,
        )
        state = motor.step(dt, out.f_out_hz, out.v_out_v, torque)
        if drive.state is DriveState.FAULT:
            trip_at = (k + 1) * dt
            break
    return state, trip_at


def running_drive(setpoint: float = 1400.0, mode: ControlMode = ControlMode.AUTO):
    motor = InductionMotor(SPEC)
    load = ConveyorLoad(SPEC)
    drive = DriveController(SPEC)
    drive.setpoint_rpm = setpoint
    drive.set_mode(mode)
    drive.start()
    return motor, load, drive


# --------------------------------------------------------------- machine model
def test_nameplate_derived_values():
    assert SPEC.synchronous_rpm == pytest.approx(1500.0)
    assert SPEC.rated_slip == pytest.approx(1 / 30, rel=1e-6)
    assert SPEC.rated_torque_nm == pytest.approx(49.39, rel=1e-3)


def test_full_load_operating_point():
    motor = InductionMotor(SPEC)
    motor.omega_rad_s = SPEC.rated_omega_rad_s
    state = motor.solve(SPEC.rated_frequency_hz, SPEC.rated_voltage_v)
    assert 13.5 <= state.current_a <= 15.2
    assert 0.84 <= state.power_factor <= 0.94
    assert 47.0 <= state.torque_nm <= 54.0
    assert state.power_in_w > state.power_out_w


def test_locked_rotor_inrush_current():
    motor = InductionMotor(SPEC)
    state = motor.solve(SPEC.rated_frequency_hz, SPEC.rated_voltage_v)
    assert state.slip == pytest.approx(1.0)
    assert 5.0 * FLC <= state.current_a <= 8.0 * FLC
    assert 1.4 * SPEC.rated_torque_nm <= state.torque_nm <= 2.4 * SPEC.rated_torque_nm


def test_no_load_current_is_magnetising_only():
    motor = InductionMotor(SPEC)
    motor.omega_rad_s = 1499.0 * 2 * math.pi / 60.0
    state = motor.solve(50.0, 400.0)
    assert state.current_a < 0.55 * FLC
    assert state.torque_nm < 0.15 * SPEC.rated_torque_nm


def test_torque_grows_with_slip_below_breakdown():
    motor = InductionMotor(SPEC)
    omega_s = 2 * math.pi * 50.0 / SPEC.pole_pairs
    torques = []
    for slip in (0.005, 0.02, 0.05, 0.10):
        motor.omega_rad_s = omega_s * (1.0 - slip)
        torques.append(motor.solve(50.0, 400.0).torque_nm)
    assert all(torques[i] < torques[i + 1] for i in range(len(torques) - 1))


def test_overspeed_produces_braking_torque():
    motor = InductionMotor(SPEC)
    omega_s = 2 * math.pi * 50.0 / SPEC.pole_pairs
    motor.omega_rad_s = 1.05 * omega_s
    assert motor.solve(50.0, 400.0).torque_nm < 0.0


def test_de_energised_motor_coasts_down():
    motor = InductionMotor(SPEC)
    motor.omega_rad_s = SPEC.rated_omega_rad_s
    load = ConveyorLoad(SPEC)
    for _ in range(200):
        motor.step(0.02, 0.0, 0.0, load.torque(motor.omega_rad_s, 0.0))
    assert 0.0 <= motor.rpm < 1400.0


def test_larger_inertia_slows_acceleration():
    fast = InductionMotor(SPEC)
    slow = InductionMotor(MotorSpec(inertia_kgm2=SPEC.inertia_kgm2 * 2))
    for _ in range(10):
        fast.step(0.01, 25.0, 200.0, 0.0)
        slow.step(0.01, 25.0, 200.0, 0.0)
    assert 0.4 < slow.omega_rad_s / fast.omega_rad_s < 0.6


# -------------------------------------------------------------------- thermal
def test_winding_heats_towards_steady_state():
    motor = InductionMotor(SPEC)
    load = ConveyorLoad(SPEC)
    start = motor.winding_temp_c
    torque = load.torque(SPEC.rated_omega_rad_s, 0.0)
    for _ in range(12000):
        motor.omega_rad_s = SPEC.rated_omega_rad_s
        motor.step(0.05, 50.0, 400.0, torque)
    assert motor.winding_temp_c > start + 10.0
    assert 55.0 < motor.winding_temp_c < 78.0


def test_stopped_motor_cools_down():
    motor = InductionMotor(SPEC)
    motor.winding_temp_c = 90.0
    for _ in range(12000):
        motor.step(0.05, 0.0, 0.0, 0.0)
    assert 55.0 < motor.winding_temp_c < 78.0


def test_sustained_overload_trips_thermal_protection():
    motor, load, drive = running_drive()
    motor.winding_temp_c = 95.0
    advance(motor, load, drive, 20.0)
    _, trip_at = advance(motor, load, drive, 2400.0, dt=0.02, disturbance=110.0)
    assert drive.trip is TripReason.THERMAL
    assert trip_at is not None and trip_at < 2400.0
    assert motor.winding_temp_c == pytest.approx(130.0, abs=1.0)


# ------------------------------------------------------------------------ PID
def test_pid_output_saturates_and_integral_does_not_wind_up():
    pid = PIDController(PIDConfig(kp=1.0, ki=1.0, out_max=5.0, integral_max=5.0))
    for _ in range(500):
        out = pid.update(10_000.0, 0.0, 0.01)
    assert out == pytest.approx(5.0)
    assert pid.integral <= 5.0 + 1e-9


def test_pid_integral_holds_output_on_zero_error():
    pid = PIDController(PIDConfig(kp=0.5, ki=0.2, kd=0.0))
    for _ in range(100):
        pid.update(100.0, 0.0, 0.01)
    held = pid.update(100.0, 100.0, 0.01)
    assert held == pytest.approx(pid.integral + pid.terms[0] + pid.terms[2])


def test_closed_loop_reaches_setpoint():
    motor, load, drive = running_drive(1400.0)
    state, _ = advance(motor, load, drive, 40.0)
    assert abs(state.rpm - 1400.0) < 2.0
    assert drive.state is DriveState.RUNNING


def test_open_loop_mode_shows_load_droop():
    motor, load, drive = running_drive(1400.0, ControlMode.MANUAL)
    state, _ = advance(motor, load, drive, 40.0)
    assert drive.mode is ControlMode.MANUAL
    assert 1400.0 - state.rpm > 15.0


def test_closed_loop_rejects_load_step():
    motor, load, drive = running_drive(1400.0)
    advance(motor, load, drive, 30.0)
    state, _ = advance(motor, load, drive, 20.0, disturbance=60.0)
    assert abs(state.rpm - 1400.0) < 3.0
    assert drive.trip is None


# ---------------------------------------------------------------------- drive
def test_ramp_follows_acceleration_time():
    motor, load, drive = running_drive(1400.0, ControlMode.MANUAL)
    advance(motor, load, drive, 1.0, dt=0.01)
    assert drive.f_out_hz == pytest.approx(drive.profile.accel_hz_s, abs=0.3)


def test_stop_command_decelerates_and_stops():
    motor, load, drive = running_drive(1400.0)
    advance(motor, load, drive, 20.0)
    drive.stop()
    state, _ = advance(motor, load, drive, 10.0, dt=0.02)
    assert drive.state is DriveState.STOPPED
    assert drive.f_out_hz == 0.0
    assert state.current_a < 1.0


def test_frequency_is_limited_at_maximum():
    motor, load, drive = running_drive(1500.0)
    advance(motor, load, drive, 60.0, dt=0.02)
    assert drive.f_out_hz <= drive.profile.max_f_hz + 1e-9


def test_vfd_voltage_law():
    profile = VfdProfile()
    assert profile.voltage(0.0) == 0.0
    assert profile.voltage(50.0) == pytest.approx(400.0)
    assert profile.voltage(60.0) == pytest.approx(400.0)
    assert profile.voltage(25.0) == pytest.approx(400.0 * 0.5 + 14.0 * 0.5)


# ----------------------------------------------------------------- protection
def test_emergency_stop_latches_until_released():
    motor, load, drive = running_drive()
    advance(motor, load, drive, 5.0)
    drive.emergency_stop()
    assert drive.state is DriveState.FAULT
    assert drive.trip is TripReason.ESTOP
    drive.reset_faults()
    assert drive.state is DriveState.FAULT
    drive.e_stop = False
    drive.reset_faults()
    assert drive.state is DriveState.STOPPED
    assert drive.trip is None


def test_instantaneous_overcurrent_waits_for_definite_time():
    interlock = SafetyInterlock(ProtectionConfig(), SPEC)
    for _ in range(10):
        interlock.evaluate(
            dt=0.02, running=True, current_a=60.0, phase_currents=(60.0,) * 3,
            winding_temp_c=50.0, rpm=900.0, setpoint_rpm=1400.0, load_torque_nm=30.0,
        )
    assert interlock.latched is None
    for _ in range(10):
        interlock.evaluate(
            dt=0.02, running=True, current_a=60.0, phase_currents=(60.0,) * 3,
            winding_temp_c=50.0, rpm=900.0, setpoint_rpm=1400.0, load_torque_nm=30.0,
        )
    assert interlock.latched is TripReason.OVERCURRENT


def test_inverse_time_curve_is_slower_at_lower_current():
    def trip_seconds(current: float) -> float:
        interlock = SafetyInterlock(ProtectionConfig(), SPEC)
        for k in range(20000):
            interlock.evaluate(
                dt=1.0, running=True, current_a=current, phase_currents=(current,) * 3,
                winding_temp_c=60.0, rpm=1390.0, setpoint_rpm=1400.0,
                load_torque_nm=30.0,
            )
            if interlock.latched is TripReason.OVERLOAD:
                return float(k)
        return math.inf

    assert trip_seconds(40.0) < trip_seconds(30.0)


def test_phase_loss_needs_sustained_imbalance():
    interlock = SafetyInterlock(ProtectionConfig(), SPEC)
    for _ in range(150):
        interlock.evaluate(
            dt=0.01, running=True, current_a=14.0, phase_currents=(14.0, 14.0, 14.0),
            winding_temp_c=60.0, rpm=1390.0, setpoint_rpm=1400.0, load_torque_nm=30.0,
        )
    assert interlock.latched is None
    for _ in range(70):
        interlock.evaluate(
            dt=0.01, running=True, current_a=14.0, phase_currents=(14.0, 14.0, 0.5),
            winding_temp_c=60.0, rpm=1390.0, setpoint_rpm=1400.0, load_torque_nm=30.0,
        )
    assert interlock.latched is TripReason.PHASE_LOSS


def test_stalled_conveyor_trips_jam_element():
    interlock = SafetyInterlock(ProtectionConfig(), SPEC)
    for _ in range(260):
        interlock.evaluate(
            dt=0.01, running=True, current_a=18.0, phase_currents=(18.0,) * 3,
            winding_temp_c=70.0, rpm=100.0, setpoint_rpm=1400.0,
            load_torque_nm=1.6 * SPEC.rated_torque_nm,
        )
    assert interlock.latched is TripReason.JAM


def test_healthy_run_produces_no_trip():
    motor, load, drive = running_drive(1400.0)
    _, trip_at = advance(motor, load, drive, 60.0, dt=0.02)
    assert trip_at is None
    assert drive.trip is None


# ------------------------------------------------------------------- energy
def test_energy_meter_accumulates_and_resets():
    motor, load, drive = running_drive(1400.0)
    advance(motor, load, drive, 30.0)
    consumed = motor.energy_kwh
    assert consumed > 0.0
    motor.reset()
    assert motor.energy_kwh == 0.0


# ------------------------------------------------------- nameplate fit proof
def test_equivalent_circuit_fits_nameplate_operating_point():
    """The fitted circuit must reproduce the nameplate point within tolerance."""
    motor = InductionMotor(SPEC)
    motor.omega_rad_s = SPEC.rated_omega_rad_s
    state = motor.solve(50.0, 400.0)

    assert state.current_a == pytest.approx(SPEC.rated_current_a, rel=0.03)
    assert state.torque_nm == pytest.approx(SPEC.rated_torque_nm, rel=0.05)
    assert state.power_factor == pytest.approx(0.86, abs=0.035)
    efficiency = state.power_out_w / state.power_in_w
    assert efficiency == pytest.approx(0.888, abs=0.03)


def test_locked_rotor_point_matches_design_ratios():
    motor = InductionMotor(SPEC)
    motor.omega_rad_s = 0.0
    state = motor.solve(50.0, 400.0)

    assert state.current_a / SPEC.rated_current_a == pytest.approx(6.5, abs=0.35)
    assert state.torque_nm / SPEC.rated_torque_nm == pytest.approx(1.75, abs=0.08)


# ------------------------------------------------------ protection latch proof
TRIP_CASES = [
    pytest.param(
        TripReason.THERMAL,
        {"winding_temp_c": 140.0},
        0.01,
        1,
        id="ansi-49-thermal",
    ),
    pytest.param(
        TripReason.OVERCURRENT,
        {"current_a": 60.0, "phase_currents": (60.0, 60.0, 60.0)},
        0.02,
        40,
        id="ansi-50-instantaneous",
    ),
    pytest.param(
        TripReason.OVERLOAD,
        {"current_a": 30.0, "phase_currents": (30.0, 30.0, 30.0)},
        1.0,
        2000,
        id="ansi-51-inverse-time",
    ),
    pytest.param(
        TripReason.PHASE_LOSS,
        {"phase_currents": (14.0, 14.0, 0.5)},
        0.01,
        80,
        id="ansi-46-47-phase-loss",
    ),
    pytest.param(
        TripReason.JAM,
        {"rpm": 100.0, "load_torque_nm": 1.6 * SPEC.rated_torque_nm,
         "current_a": 18.0, "phase_currents": (18.0, 18.0, 18.0)},
        0.01,
        300,
        id="conveyor-jam",
    ),
]
HEALTHY_STEP = {
    "running": True,
    "current_a": 14.0,
    "phase_currents": (14.0, 14.0, 14.0),
    "winding_temp_c": 60.0,
    "rpm": 1390.0,
    "setpoint_rpm": 1400.0,
    "load_torque_nm": 30.0,
}


@pytest.mark.parametrize("reason, fault, dt, limit", TRIP_CASES)
def test_every_trip_element_latches_until_acknowledged(reason, fault, dt, limit):
    interlock = SafetyInterlock(ProtectionConfig(), SPEC)
    fault_step = {**HEALTHY_STEP, **fault}
    for _ in range(limit):
        interlock.evaluate(dt=dt, **fault_step)
    assert interlock.latched is reason

    # The cause is gone, but a latched element must not self-reset.
    for _ in range(500):
        interlock.evaluate(dt=0.01, **HEALTHY_STEP)
    assert interlock.latched is reason

    interlock.reset()
    assert interlock.latched is None
    interlock.evaluate(dt=0.01, **HEALTHY_STEP)
    assert interlock.latched is None


def test_faulted_drive_holds_state_until_operator_resets():
    motor, load, drive = running_drive(1400.0)
    advance(motor, load, drive, 5.0)
    for _ in range(20):
        drive.update(
            0.02,
            rpm=motor.rpm,
            current_a=60.0,
            phase_currents=(60.0,) * 3,
            winding_temp_c=60.0,
            load_torque_nm=30.0,
        )
    assert drive.state is DriveState.FAULT
    assert drive.trip is TripReason.OVERCURRENT

    for _ in range(200):
        out = drive.update(
            0.01,
            rpm=1400.0,
            current_a=14.0,
            phase_currents=(14.0,) * 3,
            winding_temp_c=60.0,
            load_torque_nm=30.0,
        )
    assert out.f_out_hz == 0.0
    assert drive.state is DriveState.FAULT
    assert drive.trip is TripReason.OVERCURRENT

    drive.reset_faults()
    assert drive.state is DriveState.STOPPED
    assert drive.trip is None


# ------------------------------------------------- anti-windup and ramp proof
def test_pid_clamping_stops_windup_and_exits_saturation_immediately():
    config = PIDConfig(kd=0.0)
    pid = PIDController(config)
    for _ in range(2000):
        pid.update(1400.0, 400.0, 0.01)

    # An unclamped integrator would hold ki * error * t = 550 Hz, far outside
    # the +-50 Hz trim band. Clamping keeps it on the rail.
    assert pid.integral == pytest.approx(config.integral_min)
    assert abs(pid.integral) <= config.integral_max
    assert 0.055 * 1000.0 * 0.01 * 2000 > 500.0

    assert pid.update(1400.0, 1400.0, 0.01) <= 0.0
    reversed_output = pid.update(1400.0, 1450.0, 0.01)
    assert reversed_output == pytest.approx(config.out_min)


def test_vfd_ramp_obeys_acceleration_and_deceleration_limits():
    drive = DriveController(SPEC)
    drive.setpoint_rpm = 1400.0
    drive.start()

    previous = drive.f_out_hz
    for _ in range(600):
        out = drive.update(
            0.01,
            rpm=1400.0,
            current_a=14.0,
            phase_currents=(14.0,) * 3,
            winding_temp_c=60.0,
            load_torque_nm=30.0,
        )
        rise = out.f_out_hz - previous
        assert rise <= drive.profile.accel_hz_s * 0.01 + 1e-9
        assert out.v_out_v == pytest.approx(drive.profile.voltage(out.f_out_hz))
        previous = out.f_out_hz
    assert previous == pytest.approx(drive.frequency_for_rpm(1400.0))

    drive.stop()
    for _ in range(600):
        out = drive.update(
            0.01,
            rpm=0.0,
            current_a=2.0,
            phase_currents=(2.0,) * 3,
            winding_temp_c=60.0,
            load_torque_nm=0.0,
        )
        drop = previous - out.f_out_hz
        if out.f_out_hz > 0.0:
            assert drop <= drive.profile.decel_hz_s * 0.01 + 1e-9
        else:
            # Reaching the stop threshold zeroes the output in one step.
            assert drop <= drive.profile.min_f_hz + drive.profile.decel_hz_s * 0.01
        previous = out.f_out_hz
    assert drive.f_out_hz == 0.0
    assert drive.state is DriveState.STOPPED


# ------------------------------------------------------------ SCADA HMI wiring
def test_scada_app_renders_and_rebuilds_state():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60).run()

    assert not at.exception
    assert any("Conveyor drive SCADA" in block.value for block in at.markdown)

    labels = [button.label for button in at.button]
    assert "▶ Start" in labels
    assert "⏹ E-Stop" in labels
    start = next(button for button in at.button if button.label == "▶ Start")
    assert not start.disabled

    rebuild = next(b for b in at.button if b.label == "Rebuild simulator state")
    rebuild.click().run()
    assert not at.exception
    log = " ".join(block.value for block in at.markdown)
    assert "Simulator rebuilt from cold state" in log
