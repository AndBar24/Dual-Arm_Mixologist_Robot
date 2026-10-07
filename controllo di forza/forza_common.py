import numpy as np

# ---------------- geometria e DH (come task2.py) ----------------
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
y_offset, z_offset = 0.45, 0.05


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


T_0_R = np.eye(4); T_0_R[0:3, 3] = [0, -y_offset, z_offset]
T_0_L = np.eye(4); T_0_L[0:3, 3] = [0, y_offset, z_offset]


def compute_kinematics(q, T_base):
    dh_table = [
        [0, -np.pi / 2, d1, q[0]], [0, np.pi / 2, 0, q[1]],
        [0, -np.pi / 2, d3, q[2]], [0, np.pi / 2, 0, q[3]],
        [0, -np.pi / 2, d5, q[4]], [0, np.pi / 2, 0, q[5]],
        [0, 0, d7, q[6]]
    ]
    transforms = [T_base]
    T_curr = T_base
    for row in dh_table:
        T_curr = T_curr @ dh_matrix(*row)
        transforms.append(T_curr)
    return transforms


def compute_jacobian(frames):
    J = np.zeros((6, 7))
    p_e = frames[-1][0:3, 3]
    for i in range(7):
        z_i = frames[i][0:3, 2]
        p_i = frames[i][0:3, 3]
        J[0:3, i] = np.cross(z_i, p_e - p_i)
        J[3:6, i] = z_i
    return J


def orientation_error(R_e, R_d):
    n_e, s_e, a_e = R_e[:, 0], R_e[:, 1], R_e[:, 2]
    n_d, s_d, a_d = R_d[:, 0], R_d[:, 1], R_d[:, 2]
    return 0.5 * (np.cross(n_e, n_d) + np.cross(s_e, s_d) + np.cross(a_e, a_d))


def sigma_f(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def sigma_d(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4


def sigma_dd(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 60 * tau * (1 - tau) * (1 - 2 * tau)


# ---------------- parametri cinematici (Capitolo 3) ----------------
q_L_0 = np.array([-np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
K_P_GAIN, K_O_GAIN = 15.0, 5.0      # stessi guadagni del Task 1
k_dls, k_n = 0.03, 0.5
DT = 0.005

# ---------------- task 2 ----------------
r_s = 0.04
p_S = np.array([0.30, 0.0, 0.0])
z_lift, T_lift = 0.55, 1.0
A_s, f_s, T_shake = 0.03, 2.0, 2.0
u_shake = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4)])
m_S = 0.5
g0 = np.array([0.0, 0.0, -9.81])
A_AX = {'L': np.array([0.0, -1.0, 0.0]), 'R': np.array([0.0, 1.0, 0.0])}   # assi di approccio

# ---------------- contatto e forza ----------------
k_c = 1e4            # N/m
mu = 0.5
a_pk = (2 * np.pi * f_s) ** 2 * A_s * u_shake
F_MIN = np.linalg.norm(m_S * (a_pk - g0)) / (2 * mu)     # ~6.8 N
F_D = 10.0
K_CED = 2e3          # rigidezza attiva lungo l'asse di presa
S_MAX = 0.015        # saturazione correzione di forza [m]


def clik_step(q, q0, T_base, p_des, R_des, v_ff, dt, frames=None):
    """Passo CLIK con feedforward lineare (v_ff) e omega_d = 0."""
    if frames is None:
        frames = compute_kinematics(q, T_base)
    T_e = frames[-1]
    p_e, R_e = T_e[0:3, 3], T_e[0:3, 0:3]
    e_p = p_des - p_e
    e_o = orientation_error(R_e, R_des)
    v_ref = np.concatenate((v_ff + K_P_GAIN * e_p, K_O_GAIN * e_o))
    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    q_dot = J_dls @ v_ref + (np.eye(7) - J_dls @ J) @ (k_n * (q0 - q))
    return q + q_dot * dt


_GRASP = None


def get_grasp():
    """Configurazioni di presa (fase di raggiungimento del Task 2) e trasformazioni di presa."""
    global _GRASP
    if _GRASP is not None:
        return _GRASP
    targets = {
        'L': (p_S + np.array([0, r_s, 0]), np.array([0, -1.0, 0]), T_0_L, q_L_0),
        'R': (p_S + np.array([0, -r_s, 0]), np.array([0, 1.0, 0]), T_0_R, q_R_0),
    }
    out = {}
    for k, (p_g, a_k, T_b, q0) in targets.items():
        s_k = np.array([0, 0, 1.0])
        R_g = np.column_stack((np.cross(s_k, a_k), s_k, a_k))
        q = q0.copy()
        for _ in range(4000):
            fr = compute_kinematics(q, T_b)
            e_p = p_g - fr[-1][0:3, 3]
            e_o = orientation_error(fr[-1][0:3, 0:3], R_g)
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_o) < 1e-4:
                break
            q = clik_step(q, q0, T_b, p_g, R_g, np.zeros(3), 0.05, frames=fr)
        out[k] = (q.copy(), compute_kinematics(q, T_b)[-1])
    T_S0 = np.eye(4); T_S0[0:3, 3] = p_S
    inv_S0 = np.linalg.inv(T_S0)
    _GRASP = {
        'q': {'L': out['L'][0], 'R': out['R'][0]},
        'T_h': {'L': inv_S0 @ out['L'][1], 'R': inv_S0 @ out['R'][1]},
        'd0': np.linalg.norm(out['L'][1][0:3, 3] - out['R'][1][0:3, 3]),
    }
    return _GRASP


def shaker_reference(t, t_move0, motion=True):
    """Posa, velocita' e accelerazione (lineari) della terna oggetto."""
    zero = np.zeros(3)
    tm = t - t_move0
    if (not motion) or tm < 0:
        return p_S.copy(), zero, zero
    if tm <= T_lift:
        tau = tm / T_lift
        pS = p_S + np.array([0, 0, z_lift * sigma_f(tau)])
        vS = np.array([0, 0, z_lift * sigma_d(tau) / T_lift])
        aS = np.array([0, 0, z_lift * sigma_dd(tau) / T_lift ** 2])
        return pS, vS, aS
    tp = tm - T_lift
    w = 2 * np.pi * f_s
    p_lift = p_S + np.array([0, 0, z_lift])
    pS = p_lift + A_s * np.sin(w * tp) * u_shake
    vS = A_s * w * np.cos(w * tp) * u_shake
    aS = -A_s * w ** 2 * np.sin(w * tp) * u_shake
    return pS, vS, aS


def simulate(scheme='pi', eps=0.0, K_FP=5e-5, K_FI=5e-4, K_ced=K_CED,
             T_c=0.5, T_hold=0.0, motion=True, f_d=F_D, dt=DT):
    """
    Simulazione della presa bimanuale con controllo di forza.
    scheme: 'cinematico' | 'cedevolezza' | 'pi'
    eps   : variazione di diametro dello shaker [m] (ignota al controllore)
    La forza di serraggio e' f_n = k_half * (W - d), con W = d0 + eps larghezza dello shaker
    e d distanza effettiva tra le mani; k_half = k_c/2 (anello rigido) oppure k_eq/2 (cedevolezza).
    """
    G = get_grasp()
    qL, qR = G['q']['L'].copy(), G['q']['R'].copy()
    T_hL, T_hR = G['T_h']['L'], G['T_h']['R']
    W = G['d0'] + eps

    k_half = k_c / 2
    Delta = 0.0
    if scheme == 'cedevolezza':
        k_eq = K_ced * k_c / (K_ced + k_c)
        k_half = k_eq / 2
        Delta = f_d / k_eq

    t_move0 = T_c + T_hold
    t_total = t_move0 + ((T_lift + T_shake) if motion else 0.0)
    n = int(round(t_total / dt))
    aL, aR = A_AX['L'], A_AX['R']

    s_prev, I_term = 0.0, 0.0
    log = {k: [] for k in ('t', 'f', 'f_ref', 's', 'M', 'd')}

    for k in range(n + 1):
        t = k * dt
        pS, vS, aS = shaker_reference(t, t_move0, motion)

        # misura (posizioni effettive all'inizio del passo)
        fr_L = compute_kinematics(qL, T_0_L)
        fr_R = compute_kinematics(qR, T_0_R)
        d = fr_L[-1][0, 3] * 0 + fr_L[-1][1, 3] - fr_R[-1][1, 3]
        f_n = max(k_half * (W - d), 0.0)
        f_ref = f_d * float(sigma_f(t / T_c))

        # correzione lungo l'asse di presa
        if scheme == 'cinematico':
            s, s_dot = 0.0, 0.0
        elif scheme == 'cedevolezza':
            s = Delta * float(sigma_f(t / T_c))
            s_dot = Delta * float(sigma_d(t / T_c)) / T_c if t < T_c else 0.0
        else:
            e_f = f_ref - f_n
            I_try = I_term + K_FI * e_f * dt
            s_try = K_FP * e_f + I_try
            if abs(s_try) <= S_MAX:          # anti-windup: integra solo se non saturo
                I_term = I_try
                s = s_try
            else:
                s = float(np.clip(s_try, -S_MAX, S_MAX))
            s_dot = (s - s_prev) / dt if k > 0 else 0.0
        s_prev = s

        # riferimenti delle mani
        T_S = np.eye(4); T_S[0:3, 3] = pS
        T_dL, T_dR = T_S @ T_hL, T_S @ T_hR
        p_cL, p_cR = T_dL[0:3, 3] + s * aL, T_dR[0:3, 3] + s * aR

        qL = clik_step(qL, q_L_0, T_0_L, p_cL, T_dL[0:3, 0:3], vS + s_dot * aL, dt, frames=fr_L)
        qR = clik_step(qR, q_R_0, T_0_R, p_cR, T_dR[0:3, 0:3], vS + s_dot * aR, dt, frames=fr_R)

        log['t'].append(t); log['f'].append(f_n); log['f_ref'].append(f_ref)
        log['s'].append(s); log['d'].append(d)
        log['M'].append(2 * mu * f_n / np.linalg.norm(m_S * (aS - g0)))

    res = {k: np.array(v) for k, v in log.items()}
    res.update(T_c=T_c, T_hold=T_hold, t_move0=t_move0)
    return res


def stats(res, t_from):
    m = res['t'] >= t_from
    f = res['f'][m]
    return f.min(), f.max(), np.sqrt(np.mean((f - F_D) ** 2)), res['M'][m].min()