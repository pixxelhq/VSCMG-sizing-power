"""
CMG cluster in Basilisk: torque command -> steering law -> gimbal servo -> CMG dynamics -> spacecraft.

Basilisk supplies the physics:
    - the rigid spacecraft (attitude dynamics)
    - the variable-speed CMG effector (gimbal + rotor dynamics, reaction torques)

This script supplies the control chain, which runs in Python between simulation steps:
    1. Attitude law   : MRP error -> desired body torque tau_c         (PD)
    2. Steering law   : tau_c -> gimbal-rate command                    (damped pseudoinverse + null motion)
    3. Gimbal servo   : PI rate loop, gimbal torque = Kp*e + Ki*integral(e)
                        with e = rate_cmd - rate_actual (integral action rejects
                        the gyroscopic reaction from the spacecraft's own rotation)
    4. Rotor servo    : wheel torque  = Kw * (Omega0 - Omega)           (keeps rotor speed)
    5. Basilisk integrates the gimbal and rotor dynamics and the spacecraft attitude.

Usage:
    python CMG-basilisk.py                                      # run with default config.yaml
    python CMG-basilisk.py --config path/to/config.yaml         # run with custom config
    python CMG-basilisk.py --no-plot                            # print summary only
    python CMG-basilisk.py --config path/to/config.yaml --no-plot

Requires: Basilisk (pip install bsk), numpy, matplotlib, pyyaml
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import yaml
import os
import pandas as pd
import warnings
from scipy.interpolate import interp1d

from Basilisk.utilities import SimulationBaseClass, macros
from Basilisk.simulation import spacecraft, vscmgStateEffector
from Basilisk.architecture import messaging
from dashboard_generator import create_plotly_dashboard

warnings.filterwarnings('ignore', category=RuntimeWarning)


def load_config(config_path=None):
    """Load simulation configuration from YAML file."""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# Load configuration from YAML
config = load_config()

# ----------------------------------------------------------------------------
# Parameters (loaded from config.yaml)
# ----------------------------------------------------------------------------
# Spacecraft hub
M_HUB = config['spacecraft_mass']  # [kg]
I_HUB = np.array(config['spacecraft_inertia'])  # [kg m^2]

# CMG cluster: 4 CMGs in a pyramid
N_CMG = len(config['vscmg_azimuth_angles'])
SKEW = np.radians(config['skew_angle'])  # pyramid skew angle [rad]
PHIS = np.radians(np.array(config['vscmg_azimuth_angles']))  # azimuth of each gimbal axis [rad]

# Rotor and gimbal inertias [kg m^2]
IW1 = config['vscmg_wheel_inertia']
IW2 = IW3 = config['vscmg_wheel_inertia'] * 0.6
IG1 = IG2 = IG3 = config['vscmg_gimbal_inertia']
# Nominal rotor speed [rad/s]: convert from first initial wheel speed RPM
OMEGA0 = np.array(config['initial_vscmg_wheel_speeds_rpm'])[0] * 2 * np.pi / 60
H0 = IW1 * OMEGA0  # rotor angular momentum magnitude [Nms]
MASS_W, MASS_G = 2.0, 1.0

# Steering / control settings
LAM2 = 100.0  # damping of singularity-robust inverse [-]
K_NULL = 0.02  # null-motion gain (on normalised manipulability) [-]
RATE_MAX = 0.5  # gimbal rate limit [rad/s]
KG = 0.7  # gimbal rate-loop proportional gain [Nm per rad/s] (tuned for balance)
KI = 1.5  # gimbal rate-loop integral gain [Nm per rad] (tuned for balance)
KW = 0.01  # rotor speed-loop gain [Nm per rad/s]
WN, ZETA = 0.75, 0.8  # attitude bandwidth and damping [-] (tuned for balance)
KP = np.diag(WN**2 * np.diag(I_HUB))  # per-axis attitude stiffness [Nm/rad]
KD = np.diag(2 * ZETA * WN * np.diag(I_HUB))  # per-axis damping [Nm·s/rad]

DT = config['simulation_step_size']  # simulation / control step [s]
T_END = config['simulation_time']  # run length [s]

def quat_to_mrp(q):
    """Convert quaternion [q1, q2, q3, q0] to Modified Rodrigues Parameter."""
    q = np.array(q)
    q_vec = q[:3]  # [q1, q2, q3]
    q_scalar = q[3]  # q0
    mrp = q_vec / (1.0 + q_scalar)
    return mrp


def load_reference_profile(csv_path, sim_dt, sim_time):
    """Load attitude and rate profile from CSV, interpolate to simulation timesteps."""
    df = pd.read_csv(csv_path)
    times = pd.to_datetime(df['TIME'], format='ISO8601')
    t_start = times.iloc[0]
    t_seconds = (times - t_start).dt.total_seconds().values

    t_clean, mrp_clean, omega_clean = [], [], []
    seen_times = set()

    for idx, row in df.iterrows():
        t = t_seconds[idx]
        if t not in seen_times:
            seen_times.add(t)
            q = eval(row['QUATERNION'])
            w = eval(row['ANGULAR_VELOCITY'])
            t_clean.append(t)
            mrp_clean.append(quat_to_mrp(q))
            omega_clean.append(w)

    t_clean = np.array(t_clean)
    mrp_clean = np.array(mrp_clean)
    omega_clean = np.array(omega_clean)

    print(f"  Cleaned: {len(t_seconds)} -> {len(t_clean)} unique points over {t_clean[-1]:.1f}s")
    print(f"  Initial attitude (MRP): {mrp_clean[0]}")
    print(f"  Initial rate (rad/s): {omega_clean[0]}")

    # Create interpolation with extrapolation and bounds checking
    interp_mrp = interp1d(t_clean, mrp_clean, axis=0, fill_value='extrapolate', kind='cubic')
    interp_omega = interp1d(t_clean, omega_clean, axis=0, fill_value='extrapolate', kind='cubic')

    print(f"[OK] Loaded reference profile: {len(t_clean)} unique points over {t_clean[-1]:.1f}s")
    return interp_mrp, interp_omega, t_clean[-1], mrp_clean[0], omega_clean[0]  # Also return initial conditions


def euler_to_mrp(euler_deg, sequence='321'):
    """Convert Euler angles (degrees, 321 sequence) to Modified Rodrigues Parameter."""
    euler = np.radians(euler_deg)
    if sequence == '321':
        # 321 sequence: rotations about Z, Y, X axes
        yaw, pitch, roll = euler
        Cz = np.array([[np.cos(yaw), np.sin(yaw), 0],
                       [-np.sin(yaw), np.cos(yaw), 0],
                       [0, 0, 1]])
        Cy = np.array([[np.cos(pitch), 0, -np.sin(pitch)],
                       [0, 1, 0],
                       [np.sin(pitch), 0, np.cos(pitch)]])
        Cx = np.array([[1, 0, 0],
                       [0, np.cos(roll), np.sin(roll)],
                       [0, -np.sin(roll), np.cos(roll)]])
        C = Cz @ Cy @ Cx  # combined rotation matrix
    else:
        raise ValueError(f"Sequence {sequence} not implemented")

    # Extract rotation angle and axis from rotation matrix
    angle = np.arccos(np.clip((np.trace(C) - 1) / 2, -1, 1))
    if angle < 1e-6:
        axis = np.array([0, 0, 1])
    else:
        axis = np.array([C[2, 1] - C[1, 2], C[0, 2] - C[2, 0], C[1, 0] - C[0, 1]]) / (2 * np.sin(angle))

    mrp = np.tan(angle / 4) * axis
    return mrp

# Load initial attitude and angular velocity from config
euler_initial = config['initial_attitude']  # [deg]
SIGMA0 = euler_to_mrp(euler_initial, sequence='321')
OMEGA_INIT = np.array(config['initial_angular_velocity'])  # [rad/s]

# Pyramid geometry in the body frame, matching the convention in cmg_sim.py:
#   g_i : gimbal axis (ggHat)
#   t_i : spin axis at gimbal angle 0 (gsHat0)
#   gt_i: transverse axis (gtHat0 = g_i x t_i)
G = np.array([[np.sin(SKEW)*np.cos(p), np.sin(SKEW)*np.sin(p), np.cos(SKEW)] for p in PHIS])
T = np.array([[-np.sin(p), np.cos(p), 0.0] for p in PHIS])
GT = np.cross(G, T)


# ----------------------------------------------------------------------------
# CMG kinematics (Python side, used by the steering law)
# ----------------------------------------------------------------------------
def spin_axes(gamma):
    """Spin unit vectors for gimbal angles gamma (rad)."""
    return np.cos(gamma)[:, None] * T + np.sin(gamma)[:, None] * GT


def jacobian(gamma):
    """3xN Jacobian: tau_out = -A @ gamma_dot."""
    S = spin_axes(gamma)
    return (H0 * np.cross(G, S)).T


def manipulability(gamma):
    A = jacobian(gamma)
    return np.sqrt(max(np.linalg.det(A @ A.T), 0.0)) / H0**3


def manip_gradient(gamma, eps=1e-5):
    g = np.zeros(N_CMG)
    for i in range(N_CMG):
        gp = gamma.copy(); gp[i] += eps
        gm = gamma.copy(); gm[i] -= eps
        g[i] = (manipulability(gp) - manipulability(gm)) / (2 * eps)
    return g


def steer(gamma, tau_c):
    """Steering law: body torque command -> gimbal-rate command (with null motion and rate limit)."""
    # If torque command is negligible, return zero gimbal rates
    if np.linalg.norm(tau_c) < 1e-6:
        return np.zeros(N_CMG)

    try:
        A = jacobian(gamma)
        # Use damped pseudoinverse for robust singularity handling
        AAt = A @ A.T + LAM2 * np.eye(3)
        A_sharp = A.T @ np.linalg.pinv(AAt, rcond=1e-4)
        A_sharp = np.nan_to_num(A_sharp, nan=0.0, posinf=0.0, neginf=0.0)

        null_cmd = K_NULL * manip_gradient(gamma)
        d_gamma = -A_sharp @ tau_c + (np.eye(N_CMG) - A_sharp @ A) @ null_cmd
        d_gamma = np.nan_to_num(d_gamma, nan=0.0, posinf=0.0, neginf=0.0)

        peak = np.max(np.abs(d_gamma)) / RATE_MAX
        if peak > 1.0:
            d_gamma = d_gamma / peak
        return d_gamma
    except:
        return np.zeros(N_CMG)


# ----------------------------------------------------------------------------
# Basilisk setup
# ----------------------------------------------------------------------------
def build_simulation():
    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("dynProc")
    task = sim.CreateNewTask("dynTask", macros.sec2nano(DT))
    proc.addTask(task)

    # Spacecraft hub
    sc = spacecraft.Spacecraft()
    sc.ModelTag = "spacecraft"
    sc.hub.mHub = M_HUB
    sc.hub.IHubPntBc_B = I_HUB.tolist()
    sc.hub.sigma_BNInit = SIGMA0.tolist()  # [rad] from config
    sc.hub.omega_BN_BInit = OMEGA_INIT.tolist()  # [rad/s] from config
    sim.AddModelToTask("dynTask", sc)

    # CMG cluster effector
    cmgs = vscmgStateEffector.VSCMGStateEffector()
    cmgs.ModelTag = "cmgCluster"

    # Load initial conditions from config
    initial_wheel_speeds = np.array(config['initial_vscmg_wheel_speeds_rpm']) * 2 * np.pi / 60  # rpm to rad/s
    initial_gimbal_angles_rad = np.radians(np.array(config['initial_vscmg_gimbal_angles']))  # deg to rad
    initial_gimbal_rates_rad = np.radians(np.array(config['initial_vscmg_gimbal_rates']))  # deg/s to rad/s

    for i in range(N_CMG):
        cfg = messaging.VSCMGConfigMsgPayload()
        cfg.gsHat0_B = T[i].tolist()          # spin axis at gamma = 0
        cfg.gtHat0_B = GT[i].tolist()         # transverse axis
        cfg.ggHat_B = G[i].tolist()           # gimbal axis
        cfg.IW1, cfg.IW2, cfg.IW3 = IW1, IW2, IW3
        cfg.IG1, cfg.IG2, cfg.IG3 = IG1, IG2, IG3
        cfg.Omega = initial_wheel_speeds[i]  # [rad/s] from config
        cfg.gamma = initial_gimbal_angles_rad[i]  # [rad] from config
        cfg.gammaDot = initial_gimbal_rates_rad[i]  # [rad/s] from config
        cfg.massW, cfg.massG = MASS_W, MASS_G
        cfg.rWcB_B = [0.0, 0.0, 0.0]
        cfg.rGcB_B = [0.0, 0.0, 0.0]
        cfg.rWcG_B = [0.0, 0.0, 0.0]
        cfg.rGcG_B = [0.0, 0.0, 0.0]
        # Actuator and friction limits. Basilisk's defaults are unset (gammaDot_max = 0,
        # u_g_max = -1), which clamps the gimbal rate to zero, so set them explicitly.
        cfg.gammaDot_max = RATE_MAX
        cfg.u_g_min, cfg.u_g_max = -5.0, 5.0      # gimbal motor torque limits (Nm)
        cfg.u_s_min, cfg.u_s_max = -5.0, 5.0      # rotor motor torque limits (Nm)
        cfg.Omega_max = 2000.0                    # rotor speed limit (rad/s)
        cfg.U_s, cfg.U_d = 0.0, 0.0               # no gimbal Coulomb friction
        cfg.gimbalLinearFrictionRatio = 0.0
        cfg.wheelLinearFrictionRatio = 0.0
        cmgs.AddVSCMG(cfg)

    # Torque command message: gimbal and rotor motor torques (one entry per CMG)
    cmd = messaging.VSCMGArrayTorqueMsgPayload()
    cmd.gimbalTorque = [0.0] * 36
    cmd.wheelTorque = [0.0] * 36
    cmd_msg = messaging.VSCMGArrayTorqueMsg()
    cmd_msg.write(cmd)
    cmgs.cmdsInMsg.subscribeTo(cmd_msg)

    sc.addStateEffector(cmgs)
    sim.AddModelToTask("dynTask", cmgs)
    sim.InitializeSimulation()
    return sim, sc, cmgs, cmd_msg


# ----------------------------------------------------------------------------
# Main loop: Basilisk integrates physics; Python runs the control chain each step
# ----------------------------------------------------------------------------
def run(use_reference=False, interp_mrp=None, interp_omega=None, t_max=None):
    sim, sc, cmgs, cmd_msg = build_simulation()

    n_steps = int(T_END / DT)
    rate_err_int = np.zeros(N_CMG)     # integral of gimbal rate error (PI servo)

    # Reference trajectory smoothing with low-pass filter (120 second time constant)
    tau_smooth = 120.0
    alpha_smooth = DT / (DT + tau_smooth) if use_reference else 0
    sigma_ref_prev = None
    omega_ref_prev = None
    log = {k: [] for k in ["t", "att_err_deg", "sigma", "omega_body", "L_body", "gamma", "gamma_dot", "gamma_dot_cmd",
                           "u_gimbal", "u_rotor", "omega_rotor", "P_gimbal", "P_rotor", "H_norm", "H_vec"]}

    for k in range(n_steps):
        t = k * DT

        # Read the current state from Basilisk
        st = sc.scStateOutMsg.read()
        sigma = np.array(st.sigma_BN)
        omega = np.array(st.omega_BN_B)
        sp = cmgs.speedOutMsg.read()
        gamma = np.array(sp.gimbalAngles)[:N_CMG]
        gamma_dot = np.array(sp.gimbalRates)[:N_CMG]
        omega_rotor = np.array(sp.wheelSpeeds)[:N_CMG]

        # 1. Attitude law: PD on MRP error or reference tracking
        if use_reference and interp_mrp is not None:
            # Clamp time to valid range
            t_clamp = np.clip(t, 0, t_max) if t_max else t
            sigma_raw = interp_mrp(t_clamp)
            omega_raw = interp_omega(t_clamp)

            # Apply low-pass filter smoothing (20s time constant)
            if sigma_ref_prev is None:
                sigma_desired = sigma_raw
                omega_desired = omega_raw
                sigma_ref_prev = sigma_desired.copy()
                omega_ref_prev = omega_desired.copy()
            else:
                sigma_desired = alpha_smooth * sigma_raw + (1 - alpha_smooth) * sigma_ref_prev
                omega_desired = alpha_smooth * omega_raw + (1 - alpha_smooth) * omega_ref_prev
                sigma_ref_prev = sigma_desired.copy()
                omega_ref_prev = omega_desired.copy()

            sigma_error = sigma_desired - sigma
            omega_error = omega_desired - omega
            sigma_error = np.clip(sigma_error, -0.02, 0.02)
            omega_error = np.clip(omega_error, -0.003, 0.003)
            tau_c = -0.25 * KP @ (4.0 * sigma_error) - 0.25 * KD @ omega_error
        else:
            tau_c = -KP @ (4.0 * sigma) - KD @ omega

        # Saturate torque command to prevent steering law singularities
        tau_c = np.clip(tau_c, -5.0, 5.0)  # Relax saturation to allow control authority

        # Check for NaN in torque command
        if np.any(np.isnan(tau_c)):
            print(f"[BREAK] t={t}s: NaN in tau_c after control law")
            break

        # 2. Steering law: body torque -> gimbal-rate command
        gamma_dot_cmd = steer(gamma, tau_c)

        # 3. Gimbal servo: torque to track the commanded rate
        rate_err = gamma_dot_cmd - gamma_dot
        rate_err_int = np.clip(rate_err_int + DT * rate_err, -2.0, 2.0)   # anti-windup clamp
        u_gimbal = KG * rate_err + KI * rate_err_int
        u_gimbal = np.clip(u_gimbal, -2.0, 2.0)  # Aggressive clamp to prevent saturation

        # 4. Rotor servo: hold rotor speed at its nominal value
        u_rotor = KW * (OMEGA0 - omega_rotor)
        u_rotor = np.clip(u_rotor, -1.0, 1.0)  # Aggressive clamp on rotor commands

        # Send the torque commands to Basilisk
        cmd = messaging.VSCMGArrayTorqueMsgPayload()
        gimbal_list = [0.0] * 36
        wheel_list = [0.0] * 36
        for i in range(N_CMG):
            gimbal_list[i] = float(u_gimbal[i])
            wheel_list[i] = float(u_rotor[i])
        cmd.gimbalTorque = gimbal_list
        cmd.wheelTorque = wheel_list
        cmd_msg.write(cmd)

        # Log before stepping
        if k % 5 == 0:
            log["t"].append(t)
            # Compute proper attitude error
            if use_reference and interp_mrp is not None:
                sigma_ref = interp_mrp(np.clip(t, 0, t_max))
                sigma_tracking_error = sigma_ref - sigma
                att_err = np.degrees(4.0 * np.arctan(np.linalg.norm(sigma_tracking_error)))
            else:
                att_err = np.degrees(4.0 * np.arctan(np.linalg.norm(sigma)))
            log["att_err_deg"].append(att_err)
            log["sigma"].append(sigma)
            log["omega_body"].append(omega)
            L_body = I_HUB @ omega  # angular momentum [Nms]
            log["L_body"].append(L_body)
            log["gamma"].append(np.degrees(gamma))
            log["gamma_dot"].append(gamma_dot)
            log["gamma_dot_cmd"].append(gamma_dot_cmd)
            log["u_gimbal"].append(u_gimbal)
            log["u_rotor"].append(u_rotor)
            log["omega_rotor"].append(omega_rotor)
            log["P_gimbal"].append(u_gimbal * gamma_dot)
            log["P_rotor"].append(u_rotor * omega_rotor)
            H = H0 * spin_axes(gamma).sum(axis=0)
            log["H_vec"].append(H)
            log["H_norm"].append(np.linalg.norm(H))

        # Advance the physics by one step
        sim.ConfigureStopTime(macros.sec2nano((k + 1) * DT))
        sim.ExecuteSimulation()

    return {k: np.array(v) for k, v in log.items()}


def main():
    global config, M_HUB, I_HUB, N_CMG, SKEW, PHIS, IW1, IW2, IW3, IG1, IG2, IG3, H0, OMEGA0
    global DT, T_END, KP, KD, G, T, GT, SIGMA0, OMEGA_INIT

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml file")
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
        M_HUB = config['spacecraft_mass']
        I_HUB = np.array(config['spacecraft_inertia'])
        N_CMG = len(config['vscmg_azimuth_angles'])
        SKEW = np.radians(config['skew_angle'])
        PHIS = np.radians(np.array(config['vscmg_azimuth_angles']))
        IW1 = config['vscmg_wheel_inertia']
        IW2 = IW3 = config['vscmg_wheel_inertia'] * 0.6
        IG1 = IG2 = IG3 = config['vscmg_gimbal_inertia']
        OMEGA0 = np.array(config['initial_vscmg_wheel_speeds_rpm'])[0] * 2 * np.pi / 60
        H0 = IW1 * OMEGA0
        DT = config['simulation_step_size']
        T_END = config['simulation_time']
        KP = np.diag(WN**2 * np.diag(I_HUB))
        KD = np.diag(2 * ZETA * WN * np.diag(I_HUB))
        G = np.array([[np.sin(SKEW)*np.cos(p), np.sin(SKEW)*np.sin(p), np.cos(SKEW)] for p in PHIS])
        T = np.array([[-np.sin(p), np.cos(p), 0.0] for p in PHIS])
        GT = np.cross(G, T)
        SIGMA0 = euler_to_mrp(config['initial_attitude'], sequence='321')
        OMEGA_INIT = np.array(config['initial_angular_velocity'])

    print(f"Configuration: {config.get('test_case', 'default')}")
    print(f"Spacecraft mass: {M_HUB} kg, Inertia: {np.diag(I_HUB)}")
    print(f"Initial attitude (Euler 321°): {config['initial_attitude']}")
    print(f"Initial angular velocity (rad/s): {config['initial_angular_velocity']}")
    print(f"Simulation time: {T_END} s, step: {DT} s")
    print(f"CMG geometry: skew={config['skew_angle']}°, azimuths={config['vscmg_azimuth_angles']}")
    print(f"Initial wheel speeds (RPM): {config['initial_vscmg_wheel_speeds_rpm']}")
    print(f"Initial gimbal angles (deg): {config['initial_vscmg_gimbal_angles']}")
    print(f"Initial gimbal rates (deg/s): {config['initial_vscmg_gimbal_rates']}")
    print()

    # Load reference profile if enabled
    use_reference_profile = config.get('use_reference_profile', False)
    interp_mrp = None
    interp_omega = None
    t_max_ref = None

    if use_reference_profile:
        data_file = config.get('data_file')
        print(f"Loading reference profile from: {data_file}")
        interp_mrp, interp_omega, t_max_ref, sigma_ref_0, omega_ref_0 = load_reference_profile(data_file, DT, T_END)
        # Override initial conditions with CSV reference at t=0 to prevent huge tracking error
        SIGMA0 = sigma_ref_0
        OMEGA_INIT = omega_ref_0
        print(f"  Using CSV initial conditions: sigma={SIGMA0}, omega={OMEGA_INIT}")
    else:
        SIGMA0 = euler_to_mrp(config['initial_attitude'], sequence='321')
        OMEGA_INIT = np.array(config['initial_angular_velocity'])

    d = run(use_reference=use_reference_profile, interp_mrp=interp_mrp, interp_omega=interp_omega, t_max=t_max_ref)

    print(f"Final attitude error : {d['att_err_deg'][-1]:.4f} deg")
    print(f"Peak gimbal rate     : {np.max(np.abs(d['gamma_dot'])):.3f} rad/s (limit {RATE_MAX})")
    print(f"Peak gimbal power    : {np.max(np.abs(d['P_gimbal'])):.3f} W (mechanical, gimbal side)")
    print(f"Mean rotor power     : {np.mean(d['P_rotor']):.3f} W (mechanical, rotor side)")
    print(f"Peak |H| (Nms)       : {d['H_norm'].max():.2f}")

    if not args.no_plot:
        out_html = os.path.join(os.path.dirname(__file__), "cmg_basilisk_dashboard.html")
        create_plotly_dashboard(d, config, N_CMG, out_html)


if __name__ == "__main__":
    main()