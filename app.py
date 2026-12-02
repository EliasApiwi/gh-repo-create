"""SCADA / HMI for the 3-phase motor + conveyor drive simulator.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import altair as alt
import pandas as pd
import streamlit as st

from controller import (
    ControlMode,
    DriveController,
    DriveState,
    TripReason,
)
from motor_model import ConveyorLoad, InductionMotor, MotorSpec

DT = 0.02
HISTORY_POINTS = 700
SAMPLE_EVERY = 0.2
STEPS_PER_RERUN = 50

SPEC = MotorSpec()

STATE_COLOURS = {
    DriveState.STOPPED: "#6f8499",
    DriveState.STARTING: "#f4c95d",
    DriveState.RUNNING: "#3ddc97",
    DriveState.STOPPING: "#5aa9e6",
    DriveState.FAULT: "#ff5f56",
}

CSS = """
<style>
  .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1480px;}
  .hmi-hero {display:flex; flex-wrap:wrap; align-items:center; gap:14px;
             background:linear-gradient(90deg,#101a24 0%,#0d141c 60%);
             border:1px solid #1e2b38; border-left:3px solid #3ddc97;
             border-radius:4px; padding:14px 18px; margin-bottom:16px;}
  .hmi-hero h1 {font-size:1.05rem; letter-spacing:.16em; text-transform:uppercase;
                margin:0; color:#e8f1f8; font-weight:600;}
  .hmi-hero .sub {font-size:.74rem; letter-spacing:.12em; color:#6f8499;}
  .hmi-hero .tag {margin-left:auto; display:flex; gap:16px; align-items:center;
                  flex-wrap:wrap; font-size:.72rem; letter-spacing:.12em; color:#8fa3b8;}
  .badge {display:inline-flex; align-items:center; gap:8px; padding:6px 12px;
          border-radius:3px; font-size:.74rem; letter-spacing:.14em;
          text-transform:uppercase; border:1px solid currentColor;}
  .led {width:9px; height:9px; border-radius:50%; background:currentColor;
        box-shadow:0 0 8px currentColor;}
  .cap {font-size:.68rem; letter-spacing:.18em; text-transform:uppercase;
        color:#6f8499; margin-bottom:8px;}
  .gauge {text-align:center;}
  .gauge .val {font-family:"DejaVu Sans Mono",monospace; font-size:1.25rem;
               color:#e8f1f8; font-weight:600; margin-top:-62px; line-height:1.45;}
  .gauge .unit {font-size:.62rem; color:#6f8499; letter-spacing:.1em;}
  .gauge .lbl {font-size:.64rem; letter-spacing:.13em; text-transform:uppercase;
               color:#8fa3b8; margin-top:4px;}
  .annun {display:flex; flex-wrap:wrap; gap:8px; margin:16px 0 6px;}
  .chip {font-size:.66rem; letter-spacing:.1em; text-transform:uppercase;
         padding:5px 10px; border-radius:3px; border:1px solid #263646;
         color:#8fa3b8; background:#0e151d;}
  .chip.on {color:#0b0f14; background:#ff5f56; border-color:#ff5f56; font-weight:700;}
  .chip.warn {color:#0b0f14; background:#f4c95d; border-color:#f4c95d; font-weight:700;}
  .chip.ok {color:#3ddc97; border-color:#2a4a3f;}
  .kv {display:flex; justify-content:space-between; gap:12px; font-size:.8rem;
       padding:5px 0; border-bottom:1px dashed #1a2633; color:#b9c8d6;}
  .kv b {color:#e8f1f8; font-weight:600; font-variant-numeric:tabular-nums;}
  .log {font-family:"DejaVu Sans Mono",monospace; font-size:.73rem;
        color:#9fb2c4; max-height:196px; overflow:auto;}
  .log div {padding:3px 0; border-bottom:1px solid #16202b;}
  .stButton button {width:100%; border-radius:3px; letter-spacing:.08em;
                    text-transform:uppercase; font-size:.76rem;}
  button[kind="primary"] p, [data-testid="stBaseButton-primary"] p,
  button[kind="primary"], [data-testid="stBaseButton-primary"] {
     color:#06121a !important; font-weight:600;}
  .stButton button:disabled {opacity:1 !important; background:#163024 !important;
                             border:1px solid #24483a !important;}
  .stButton button:disabled p {color:#a9c3b4 !important;}
  div[data-testid="stSlider"] div[data-baseweb="slider"] {color:#c3d2df !important;}
  div[data-testid="stSlider"] div[data-baseweb="slider"] * {color:#c3d2df !important;}
  [data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"],
  [data-testid="stTickBarMax"] {color:#06121a !important; font-weight:700;}
  .st-key-desk, .st-key-inst, .st-key-trend1, .st-key-trend2, .st-key-trend3,
  .st-key-telemetry, .st-key-events {background:#111821; border:1px solid #1e2b38;
                                     border-radius:4px; padding:14px 16px;}
</style>
"""


@dataclass
class Simulator:
    motor: InductionMotor = field(default_factory=InductionMotor)
    load: ConveyorLoad = field(default_factory=ConveyorLoad)
    drive: DriveController = field(default_factory=DriveController)
    t: float = 0.0
    disturbance: float = 0.0
    time_scale: float = 1.0
    phase_loss: bool = False
    state: object = None
    history: list = field(default_factory=list)
    events: list = field(default_factory=list)
    _last_sample: float = 0.0
    _last_trip: object = None

    def __post_init__(self) -> None:
        self.state = self.motor.solve(0.0, 0.0)
        self.log("SYSTEM", "Simulator initialised, drive ready")

    def log(self, kind: str, message: str) -> None:
        self.events.insert(0, (self.t, kind, message))
        del self.events[80:]

    def phases(self) -> tuple[float, float, float]:
        return (1.0, 1.0, 0.02) if self.phase_loss else (1.0, 1.0, 1.0)

    def step(self) -> None:
        torque = self.load.torque(self.motor.omega_rad_s, self.disturbance)
        state = self.state
        out = self.drive.update(
            DT,
            rpm=self.motor.rpm,
            current_a=state.current_a,
            phase_currents=tuple(state.current_a * s for s in self.phases()),
            winding_temp_c=self.motor.winding_temp_c,
            load_torque_nm=torque,
        )
        self.state = self.motor.step(DT, out.f_out_hz, out.v_out_v, torque)
        self.t += DT

        if out.trip is not None and out.trip is not self._last_trip:
            self.log("TRIP", out.trip.value)
            self._last_trip = out.trip
        if self.t - self._last_sample >= SAMPLE_EVERY:
            self._sample(torque)

    def _sample(self, torque: float) -> None:
        s, pid = self.state, self.drive.pid
        self._last_sample = self.t
        self.history.append(
            (
                round(self.t, 1),
                round(self.drive.setpoint_rpm, 0),
                round(s.rpm, 1),
                round(s.current_a, 2),
                round(s.currents_a[0], 1),
                round(s.currents_a[1], 1),
                round(s.currents_a[2], 1),
                round(self.motor.winding_temp_c, 1),
                round(self.drive.f_out_hz, 2),
                round(pid.integral + pid.terms[0] + pid.terms[2], 2),
                round(s.torque_nm, 1),
                round(torque, 1),
            )
        )
        del self.history[:-HISTORY_POINTS]

    @property
    def active(self) -> bool:
        return (
            self.drive.state is not DriveState.STOPPED
            or self.motor.rpm > 1.0
            or self.motor.winding_temp_c > self.motor.spec.ambient_c + 0.5
        )

    def reset(self) -> None:
        scale, disturbance = self.time_scale, self.disturbance
        fresh = Simulator(time_scale=scale, disturbance=disturbance)
        self.__dict__.update(fresh.__dict__)
        self.log("SYSTEM", "Simulator rebuilt from cold state")


def fault_reset(sim: Simulator) -> None:
    if sim.drive.e_stop:
        sim.log("CMD", "Reset blocked - E-Stop still latched")
        return
    sim.drive.reset_faults()
    sim._last_trip = None
    if sim.drive.trip is None:
        sim.log("CMD", "Faults reset, drive ready")


# --------------------------------------------------------------------- widgets
def gauge(
    label: str,
    value: float,
    unit: str,
    lo: float,
    hi: float,
    warn: float | None = None,
    alarm: float | None = None,
    decimals: int = 0,
) -> str:
    frac = min(1.0, max(0.0, (value - lo) / (hi - lo) if hi > lo else 0.0))
    if alarm is not None and value >= alarm:
        colour = "#ff5f56"
    elif warn is not None and value >= warn:
        colour = "#f4c95d"
    else:
        colour = "#3ddc97"
    circumference = 2 * 3.14159 * 42
    arc = 0.75 * circumference
    return f"""
    <div class="gauge">
      <svg viewBox="0 0 100 100" width="112" height="112">
        <circle cx="50" cy="50" r="42" fill="none" stroke="#1b2733"
                stroke-width="8" stroke-linecap="round"
                stroke-dasharray="{arc:.1f} {circumference:.1f}"
                transform="rotate(135 50 50)"/>
        <circle cx="50" cy="50" r="42" fill="none" stroke="{colour}"
                stroke-width="8" stroke-linecap="round"
                stroke-dasharray="{arc * frac:.1f} {circumference:.1f}"
                transform="rotate(135 50 50)"/>
        <circle cx="50" cy="50" r="34" fill="#0d141c"/>
      </svg>
      <div class="val">{value:,.{decimals}f}<div class="unit">{unit}</div></div>
      <div class="lbl">{label}</div>
    </div>
    """


def status_badge(state: DriveState) -> str:
    colour = STATE_COLOURS[state]
    return (
        f'<span class="badge" style="color:{colour}">'
        f'<span class="led"></span>{state.value}</span>'
    )


def annunciator(sim: Simulator) -> str:
    trip = sim.drive.trip
    warn = sim.motor.winding_temp_c >= sim.drive.interlock.config.thermal_warn_c

    def chip(name: str, cls: str) -> str:
        return f'<span class="chip {cls}">{name}</span>'

    chips = [
        chip("E-STOP", "on" if sim.drive.e_stop else ""),
        chip("49 THERMAL", "on" if trip is TripReason.THERMAL else ("warn" if warn else "")),
        chip("50 OVERCURRENT", "on" if trip is TripReason.OVERCURRENT else ""),
        chip("51 OVERLOAD", "on" if trip is TripReason.OVERLOAD else ""),
        chip("46/47 PHASE LOSS", "on" if trip is TripReason.PHASE_LOSS else ("on" if sim.phase_loss else "")),
        chip("JAM", "on" if trip is TripReason.JAM else ""),
        chip("VFD READY", "ok" if sim.drive.ready else ""),
    ]
    return '<div class="annun">' + "".join(chips) + "</div>"


# ---------------------------------------------------------------------- charts
def _theme(chart: alt.Chart, height: int = 168) -> alt.LayerChart:
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#7d93a8",
            titleColor="#8fa3b8",
            gridColor="#1a2531",
            domainColor="#243343",
            tickColor="#243343",
            labelFontSize=10,
            titleFontSize=10,
        )
        .configure_legend(labelColor="#8fa3b8", titleColor="#8fa3b8", labelFontSize=10)
    )


def speed_chart(df: pd.DataFrame) -> alt.LayerChart:
    base = alt.Chart(df).encode(
        x=alt.X("t:Q", title=None, axis=alt.Axis(format=".0f", tickMinStep=1))
    )
    target = base.mark_line(color="#f4c95d", strokeDash=[5, 4], strokeWidth=1.4).encode(
        y=alt.Y("setpoint:Q", title="speed  rpm", scale=alt.Scale(domain=[0, 1600]))
    )
    actual = base.mark_line(color="#3ddc97", strokeWidth=1.8).encode(y="rpm:Q")
    return _theme(target + actual)


def current_chart(df: pd.DataFrame) -> alt.LayerChart:
    base = alt.Chart(df).encode(
        x=alt.X("t:Q", title=None, axis=alt.Axis(format=".0f", tickMinStep=1))
    )
    phases = (
        base.transform_fold(["ia", "ib", "ic"], as_=["phase", "amps"])
        .mark_line(strokeWidth=1.0)
        .encode(
            y=alt.Y("amps:Q", title="current  A"),
            color=alt.Color(
                "phase:N",
                scale=alt.Scale(
                    domain=["ia", "ib", "ic"], range=["#5aa9e6", "#3ddc97", "#c792ea"]
                ),
                legend=alt.Legend(orient="top", direction="horizontal", title=None),
            ),
        )
    )
    thermal = base.mark_line(color="#ff9f43", strokeWidth=1.6).encode(
        y=alt.Y("temp:Q", title="winding  °C")
    )
    return _theme((phases + thermal).resolve_scale(y="independent"), height=186)


def effort_chart(df: pd.DataFrame) -> alt.LayerChart:
    base = alt.Chart(df).encode(
        x=alt.X(
            "t:Q",
            axis=alt.Axis(format=".0f", tickMinStep=1, title="simulated time  s"),
        )
    )
    zero = base.mark_rule(color="#243343", strokeDash=[3, 3]).encode(y=alt.datum(0))
    trim = base.mark_area(
        color="#c792ea", opacity=0.25, line={"color": "#c792ea", "strokeWidth": 1.2}
    ).encode(y="trim:Q")
    freq = base.mark_line(color="#5aa9e6", strokeWidth=1.6).encode(
        y=alt.Y("freq:Q", title="Hz", scale=alt.Scale(zero=False))
    )
    return _theme(trim + zero + freq, height=176)


# ------------------------------------------------------------------------ page
st.set_page_config(
    page_title="Conveyor Drive SCADA - 7.5 kW",
    page_icon="⚙️",
    layout="wide",
)
st.markdown(CSS, unsafe_allow_html=True)

if "sim" not in st.session_state:
    st.session_state.sim = Simulator()
sim: Simulator = st.session_state.sim

drive, motor, last = sim.drive, sim.motor, sim.state
pid_total = drive.pid.integral + drive.pid.terms[0] + drive.pid.terms[2]

st.markdown(
    f"""
    <div class="hmi-hero">
      <div>
        <h1>Conveyor drive SCADA</h1>
        <div class="sub">3-phase induction motor · 7.5 kW · 400 V · 50 Hz · VFD + PID</div>
      </div>
      <div class="tag">
        <span>T = {sim.t:7.1f} s</span>
        <span>{drive.mode.value} CONTROL</span>
        {status_badge(drive.state)}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1, 2.1], gap="medium")

with left, st.container(border=True, key="desk"):
    st.markdown('<div class="cap">Operator control desk</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    if b1.button(
        "▶ Start",
        type="primary",
        disabled=not drive.ready or drive.state in (DriveState.RUNNING, DriveState.STARTING),
    ):
        drive.start()
        sim.log("CMD", "Start command issued")
        st.rerun()
    if b2.button("■ Stop", disabled=drive.state in (DriveState.STOPPED, DriveState.FAULT)):
        drive.stop()
        sim.log("CMD", "Stop command issued")
        st.rerun()
    b3, b4 = st.columns(2)
    if drive.e_stop:
        if b3.button("⏹ Release E-Stop", type="primary"):
            drive.e_stop = False
            drive.reset_faults()
            sim._last_trip = None
            sim.log("CMD", "E-Stop released, faults reset")
            st.rerun()
    elif b3.button("⏹ E-Stop"):
        drive.emergency_stop()
        sim.log("CMD", "Emergency stop actuated")
        st.rerun()
    if b4.button("⟲ Reset", disabled=drive.trip is None or drive.e_stop):
        fault_reset(sim)
        st.rerun()

    mode = st.radio(
        "Control mode",
        ["AUTO (PID)", "MANUAL (V/f)"],
        horizontal=True,
        index=0 if drive.mode is ControlMode.AUTO else 1,
    )
    chosen = ControlMode.AUTO if mode.startswith("AUTO") else ControlMode.MANUAL
    if chosen is not drive.mode:
        drive.set_mode(chosen)
        sim.log("CMD", f"Mode changed to {chosen.value}")

    speed_sp = st.slider("Speed setpoint (rpm)", 0, 1500, int(drive.setpoint_rpm), 10)
    drive.setpoint_rpm = float(speed_sp)
    sim.disturbance = float(st.slider("Load disturbance (%)", 0, 150, int(sim.disturbance), 5))

with right, st.container(border=True, key="inst"):
    st.markdown('<div class="cap">Live instrumentation</div>', unsafe_allow_html=True)
    g1, g2, g3 = st.columns(3)
    g1.markdown(gauge("Actual speed", last.rpm, "rpm", 0, 1600), unsafe_allow_html=True)
    g2.markdown(
        gauge("Line current", last.current_a, "A rms", 0, 60,
              warn=1.15 * SPEC.rated_current_a, alarm=3.0 * SPEC.rated_current_a, decimals=1),
        unsafe_allow_html=True,
    )
    g3.markdown(
        gauge("Stator torque", last.torque_nm, "N·m", -40, 160,
              warn=1.2 * SPEC.rated_torque_nm, decimals=1),
        unsafe_allow_html=True,
    )
    g4, g5, g6 = st.columns(3)
    g4.markdown(
        gauge("Winding temp", motor.winding_temp_c, "°C", 0, 160, warn=112, alarm=130, decimals=1),
        unsafe_allow_html=True,
    )
    g5.markdown(
        gauge("Power factor", abs(last.power_factor), "cos φ", 0, 1, decimals=2),
        unsafe_allow_html=True,
    )
    g6.markdown(gauge("VFD frequency", drive.f_out_hz, "Hz", 0, 50, decimals=1), unsafe_allow_html=True)

st.markdown(annunciator(sim), unsafe_allow_html=True)

if sim.history:
    df = pd.DataFrame(
        sim.history,
        columns=[
            "t", "setpoint", "rpm", "amps", "ia", "ib", "ic",
            "temp", "freq", "trim", "torque", "load",
        ],
    )
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True, key="trend1"):
        st.markdown('<div class="cap">Speed regulation</div>', unsafe_allow_html=True)
        st.altair_chart(speed_chart(df), use_container_width=True)
    with c2, st.container(border=True, key="trend2"):
        st.markdown('<div class="cap">3-phase current &amp; thermal rise</div>', unsafe_allow_html=True)
        st.altair_chart(current_chart(df), use_container_width=True)
    with st.container(border=True, key="trend3"):
        st.markdown('<div class="cap">Control effort u(t) — PID trim and VFD frequency</div>', unsafe_allow_html=True)
        st.altair_chart(effort_chart(df), use_container_width=True)

p1, p2 = st.columns(2, gap="medium")
with p1, st.container(border=True, key="telemetry"):
    rows = [
        ("Setpoint", f"{drive.setpoint_rpm:.0f} rpm"),
        ("Reference frequency", f"{drive.frequency_for_rpm(drive.setpoint_rpm):.2f} Hz"),
        ("VFD output", f"{drive.f_out_hz:.2f} Hz / {drive.profile.voltage(drive.f_out_hz):.1f} V"),
        ("Speed error", f"{drive.setpoint_rpm - last.rpm:+.1f} rpm"),
        ("PID output", f"{pid_total:+.2f} Hz"),
        ("P / I / D", f"{drive.pid.terms[0]:+.2f} / {drive.pid.terms[1]:+.2f} / {drive.pid.terms[2]:+.2f} Hz"),
        ("Slip", f"{last.slip * 100:+.2f} %" if last.current_a > 0.2 else "—"),
        ("Power in", f"{last.power_in_w / 1000:.2f} kW"),
        ("Energy", f"{motor.energy_kwh:.3f} kWh"),
        ("Load torque", f"{sim.load.torque(motor.omega_rad_s, sim.disturbance):.1f} N·m"),
    ]
    st.markdown(
        '<div class="cap">Drive telemetry</div>'
        + "".join(f'<div class="kv"><span>{k}</span><b>{v}</b></div>' for k, v in rows),
        unsafe_allow_html=True,
    )

with p2, st.container(border=True, key="events"):
    log_html = "".join(
        f"<div>{t:8.1f}s · {kind:8} · {msg}</div>" for t, kind, msg in sim.events[:14]
    )
    st.markdown(
        '<div class="cap">Alarm &amp; event log</div>'
        f'<div class="log">{log_html or "<div>no events</div>"}</div>',
        unsafe_allow_html=True,
    )

with st.expander("PID tuning, drive profile and protection settings", expanded=True):
    t1, t2 = st.columns(2)
    with t1:
        st.markdown('<div class="cap">PID controller</div>', unsafe_allow_html=True)
        cfg = drive.pid_config
        kp = st.slider("Kp  (Hz/rpm)", 0.0, 1.0, float(cfg.kp), 0.01)
        ki = st.slider("Ki  (Hz/rpm/s)", 0.0, 0.4, float(cfg.ki), 0.005)
        kd = st.slider("Kd  (Hz·s/rpm)", 0.0, 0.1, float(cfg.kd), 0.002)
        if (kp, ki, kd) != (cfg.kp, cfg.ki, cfg.kd):
            drive.pid_config = replace(cfg, kp=kp, ki=ki, kd=kd)
            drive.pid.config = drive.pid_config

        st.markdown('<div class="cap">VFD profile</div>', unsafe_allow_html=True)
        accel = st.slider("Acceleration (Hz/s)", 2, 30, int(drive.profile.accel_hz_s))
        decel = st.slider("Deceleration (Hz/s)", 2, 30, int(drive.profile.decel_hz_s))
        if (accel, decel) != (drive.profile.accel_hz_s, drive.profile.decel_hz_s):
            drive.profile = replace(
                drive.profile, accel_hz_s=float(accel), decel_hz_s=float(decel)
            )
    with t2:
        st.markdown('<div class="cap">Simulator</div>', unsafe_allow_html=True)
        sim.time_scale = float(
            st.select_slider("Time acceleration", options=[1, 5, 20], value=int(sim.time_scale))
        )
        injected = st.toggle("Simulate supply phase loss", value=sim.phase_loss)
        if injected != sim.phase_loss:
            sim.phase_loss = injected
            sim.log("TEST", "Phase loss injection " + ("applied" if injected else "cleared"))
        if st.button("Rebuild simulator state"):
            sim.reset()
            st.rerun()

        prot = drive.interlock.config
        st.markdown(
            f"""
| Protection | Setting |
|---|---|
| ANSI 49 thermal | {prot.thermal_trip_c:.0f} °C (warn {prot.thermal_warn_c:.0f} °C) |
| ANSI 50 instantaneous | {prot.overcurrent_instant_a:.0f} A / {prot.overcurrent_time_s * 1000:.0f} ms |
| ANSI 51 inverse time | {prot.overcurrent_pickup_ratio:.2f} × FLC, K = {prot.inverse_time_k_s:.0f} s |
| ANSI 46/47 phase loss | > {prot.phase_loss_imbalance * 100:.0f} % imbalance, {prot.phase_loss_time_s:.1f} s |
| Jam / overtorque | {prot.jam_speed_ratio * 100:.0f} % speed or {prot.jam_torque_ratio:.2f} T_N, {prot.jam_time_s:.1f} s |
| Motor inertia | {SPEC.inertia_kgm2:.2f} kg·m² |
"""
        )

if sim.active:
    for _ in range(max(1, round(STEPS_PER_RERUN * sim.time_scale))):
        sim.step()
    time.sleep(0.05)
    st.rerun()
