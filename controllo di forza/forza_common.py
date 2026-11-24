"""
Controllo di forza della presa bimanuale (Task 2, Cap. 9).
Anello interno: CLIK con anticipo (eq. 9.19), cinematico. Contatto: molla lineare unilaterale k_c (eq. 9.3-9.4).
Parametri aggiornati: A_s = 0.10 m, m_S = 0.6 kg (shaker pieno), f_d = 1.5 f_min.
Pose di presa = quelle del Cap. 4 (non piu' ricalcolate con un CLIK a passo 0.05 s).
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------------- geometria e DH ----------------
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


# ---------------- parametri cinematici (guadagni del Task 1, Cap. 4) ----------------
K_P_GAIN, K_O_GAIN = 15.0, 5.0
k_dls, k_n = 0.03, 0.5
DT = 0.005

# ---------------- Task 2 ----------------
r_s = 0.04
p_S = np.array([0.30, 0.0, 0.0])
z_lift, T_lift = 0.55, 1.0
A_s, f_s, T_shake = 0.10, 2.0, 2.0          # A_s = 0.10 m
u_shake = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4)])
m_S = 0.6                                    # shaker pieno (Cap. 7 e 8)
g0 = np.array([0.0, 0.0, -9.81])
A_AX = {'L': np.array([0.0, -1.0, 0.0]), 'R': np.array([0.0, 1.0, 0.0])}

# pose di presa del Cap. 4 (gradi)
Q_PRESA = {'L': np.radians([-163.49, -115.50, -82.54, -105.18, -140.30, -0.33, 166.85]),
           'R': np.radians([-102.47, -158.37, -135.46, -105.46, -121.16, -67.64, -147.09])}

# ---------------- contatto e forza ----------------
k_c = 1e4            # N/m (valore di progetto)
mu = 0.5
a_pk = (2 * np.pi * f_s) ** 2 * A_s * u_shake
F_MIN = np.linalg.norm(m_S * (a_pk - g0)) / (2 * mu)      # eq. (9.5)
F_D = round(1.5 * F_MIN, 1)                                # coefficiente di sicurezza 1.5
K_CED = 2e3
S_MAX = 0.015
K_FP, K_FI = 5e-5, 5e-4


def clik_step(q, q0, T_base, p_des, R_des, v_ff, dt, frames=None):
    if frames is None:
        frames = compute_kinematics(q, T_base)
    T_e = frames[-1]
    p_e, R_e = T_e[0:3, 3], T_e[0:3, 0:3]
    v_ref = np.concatenate((v_ff + K_P_GAIN * (p_des - p_e), K_O_GAIN * orientation_error(R_e, R_des)))
    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    return q + (J_dls @ v_ref + (np.eye(7) - J_dls @ J) @ (k_n * (q0 - q))) * dt


_GRASP = None


def get_grasp():
    """Configurazioni di presa del Cap. 4 e trasformazioni di presa nel sistema {S}."""
    global _GRASP
    if _GRASP is None:
        fL = compute_kinematics(Q_PRESA['L'], T_0_L)[-1]
        fR = compute_kinematics(Q_PRESA['R'], T_0_R)[-1]
        T_S0 = np.eye(4); T_S0[0:3, 3] = p_S
        inv_S0 = np.linalg.inv(T_S0)
        _GRASP = {'q': Q_PRESA, 'T_h': {'L': inv_S0 @ fL, 'R': inv_S0 @ fR},
                  'd0': np.linalg.norm(fL[0:3, 3] - fR[0:3, 3])}
    return _GRASP


def shaker_reference(t, t_move0, motion=True):
    zero = np.zeros(3)
    tm = t - t_move0
    if (not motion) or tm < 0:
        return p_S.copy(), zero, zero
    if tm <= T_lift:
        tau = tm / T_lift
        return (p_S + np.array([0, 0, z_lift * sigma_f(tau)]),
                np.array([0, 0, z_lift * sigma_d(tau) / T_lift]),
                np.array([0, 0, z_lift * sigma_dd(tau) / T_lift ** 2]))
    tp = tm - T_lift
    w = 2 * np.pi * f_s
    p_lift = p_S + np.array([0, 0, z_lift])
    return (p_lift + A_s * np.sin(w * tp) * u_shake, A_s * w * np.cos(w * tp) * u_shake,
            -A_s * w ** 2 * np.sin(w * tp) * u_shake)


def simulate(scheme='pi', eps=0.0, K_FP=K_FP, K_FI=K_FI, K_ced=K_CED,
             T_c=0.5, T_hold=0.0, motion=True, f_d=None, dt=DT):
    """scheme: 'cinematico' | 'cedevolezza' | 'pi'.  eps: variazione del diametro dello shaker (ignota al controllore)."""
    f_d = F_D if f_d is None else f_d
    G = get_grasp()
    qL0, qR0 = G['q']['L'], G['q']['R']
    qL, qR = qL0.copy(), qR0.copy()
    T_hL, T_hR = G['T_h']['L'], G['T_h']['R']
    W = G['d0'] + eps

    k_half, Delta = k_c / 2, 0.0
    if scheme == 'cedevolezza':
        k_eq = K_ced * k_c / (K_ced + k_c)
        k_half, Delta = k_eq / 2, f_d / k_eq

    t_move0 = T_c + T_hold
    t_total = t_move0 + ((T_lift + T_shake) if motion else 0.0)
    n = int(round(t_total / dt))
    aL, aR = A_AX['L'], A_AX['R']
    s_prev, I_term = 0.0, 0.0
    log = {k: [] for k in ('t', 'f', 'f_ref', 's', 'M', 'd')}

    for k in range(n + 1):
        t = k * dt
        pS, vS, aS = shaker_reference(t, t_move0, motion)
        fr_L, fr_R = compute_kinematics(qL, T_0_L), compute_kinematics(qR, T_0_R)
        d = fr_L[-1][1, 3] - fr_R[-1][1, 3]                  # distanza lungo l'asse di presa (y)
        f_n = max(k_half * (W - d), 0.0)
        f_ref = f_d * float(sigma_f(t / T_c))

        if scheme == 'cinematico':
            s, s_dot = 0.0, 0.0
        elif scheme == 'cedevolezza':
            s = Delta * float(sigma_f(t / T_c))
            s_dot = Delta * float(sigma_d(t / T_c)) / T_c if t < T_c else 0.0
        else:
            e_f = f_ref - f_n
            I_try = I_term + K_FI * e_f * dt
            s_try = K_FP * e_f + I_try
            if abs(s_try) <= S_MAX:                           # anti-windup
                I_term, s = I_try, s_try
            else:
                s = float(np.clip(s_try, -S_MAX, S_MAX))
            s_dot = (s - s_prev) / dt if k > 0 else 0.0
        s_prev = s

        T_S = np.eye(4); T_S[0:3, 3] = pS
        T_dL, T_dR = T_S @ T_hL, T_S @ T_hR
        p_cL, p_cR = T_dL[0:3, 3] + s * aL, T_dR[0:3, 3] + s * aR
        # riferimento nel nullo: configurazione di presa q^(0) (eq. 4.22 / 9.19)
        qL = clik_step(qL, qL0, T_0_L, p_cL, T_dL[0:3, 0:3], vS + s_dot * aL, dt, frames=fr_L)
        qR = clik_step(qR, qR0, T_0_R, p_cR, T_dR[0:3, 0:3], vS + s_dot * aR, dt, frames=fr_R)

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


if __name__ == '__main__':
    G = get_grasp()
    k_eq = K_CED * k_c / (K_CED + k_c)
    print(f"d0 = {G['d0']:.5f} m | f_min = {F_MIN:.2f} N (m_S = {m_S} kg, A_s = {A_s} m) | f_d = {F_D} N | "
          f"Delta = f_d/k_eq = {1e3 * F_D / k_eq:.2f} mm | sensibilita' k_eq/2 = {k_eq / 2:.1f} N/mm... (N/m: {k_eq / 2:.0f})")
    a_lift = z_lift * 5.7735 / T_lift ** 2
    print(f"f_min sollevamento = {np.linalg.norm(m_S * (np.array([0, 0, a_lift]) - g0)) / (2 * mu):.2f} N")

    res = {nm: simulate(nm) for nm in ('cinematico', 'cedevolezza', 'pi')}
    names = {'cinematico': 'Presa cinematica', 'cedevolezza': 'Cedevolezza attiva', 'pi': 'Ibrido con PI'}
    print("\n=== TABELLA 9.3 (t >= fine chiusura: sollevamento + shaking) ===")
    rows = []
    for nm, r in res.items():
        fmin_, fmax_, rms, Mmin = stats(r, r['t_move0'])
        sh = r['t'] >= r['t_move0'] + T_lift
        print(f"{names[nm]:20s}: min fn {fmin_:6.2f} | max fn {fmax_:6.2f} | rms {rms:6.2f} | min M {Mmin:5.2f} "
              f"| (shaking: fn {r['f'][sh].min():.2f}-{r['f'][sh].max():.2f}, M {r['M'][sh].min():.2f})")
        rows.append(f"{names[nm]} & {fmin_:.2f} & {fmax_:.2f} & {rms:.2f} & {Mmin:.2f} \\\\")
    print("Righe LaTeX:"); [print(x) for x in rows]

    print("\n=== TABELLA 9.4 (forza a regime a fine chiusura, shaker fermo) ===")
    rows4 = []
    for eps in (-1e-3, 0.0, 1e-3):
        rc = simulate('cedevolezza', eps=eps, motion=False, T_hold=1.5)
        rp = simulate('pi', eps=eps, motion=False, T_hold=1.5)
        pred = F_D + k_eq * eps / 2
        print(f"eps = {1e3 * eps:+.0f} mm: cedevolezza prev. {pred:.2f} | sim {rc['f'][-1]:.2f} | PI sim {rp['f'][-1]:.2f}")
        rows4.append(f"{1e3 * eps:+.0f} & {pred:.2f} & {rc['f'][-1]:.2f} & {rp['f'][-1]:.2f} \\\\")
    print("Righe LaTeX:"); [print(x) for x in rows4]

    # ---- grafici ----
    r = res['pi']; t = r['t']
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    a1.plot(t, r['f'], 'k-', label='$f_n$ (PI)'); a1.plot(t, r['f_ref'], 'b--', label='$f_d(t)$')
    a1.axhline(F_MIN, color='r', linestyle=':', label='$f_{min}$ (picco shaking)'); a1.set_ylabel('$f_n$ [N]'); a1.legend()
    a2.plot(t, r['M'], 'g-'); a2.axhline(1.0, color='r', linestyle=':'); a2.set_ylabel('$M(t)$'); a2.set_xlabel('Tempo [s]')
    for ax in (a1, a2):
        ax.axvline(r['T_c'], color='k', linestyle=':', alpha=0.5); ax.axvline(r['t_move0'] + T_lift, color='k', linestyle=':', alpha=0.5)
        ax.grid(True, linestyle='--', alpha=0.6)
    a1.set_title('(a) Forza di serraggio'); a2.set_title("(b) Margine di aderenza")
    plt.tight_layout(); plt.savefig('forza_task2.png', dpi=300, bbox_inches='tight')

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for nm, st, col in (('cinematico', ':', 'gray'), ('cedevolezza', '--', 'b'), ('pi', '-', 'k')):
        ax.plot(res[nm]['t'], res[nm]['f'], st, color=col, label=names[nm])
    ax.axhline(F_D, color='g', linestyle='-.', alpha=0.6, label='$f_d$'); ax.axhline(F_MIN, color='r', linestyle=':', label='$f_{min}$')
    ax.set_xlabel('Tempo [s]'); ax.set_ylabel('$f_n$ [N]'); ax.legend(); ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout(); plt.savefig('forza_confronto.png', dpi=300, bbox_inches='tight')

    eps_l = np.linspace(-1e-3, 1e-3, 5)
    fc = [simulate('cedevolezza', eps=e, motion=False, T_hold=1.5)['f'][-1] for e in eps_l]
    fp = [simulate('pi', eps=e, motion=False, T_hold=1.5)['f'][-1] for e in eps_l]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(1e3 * eps_l, fc, 'o--', label='cedevolezza'); ax.plot(1e3 * eps_l, fp, 's-', label='PI')
    ax.plot(1e3 * eps_l, F_D + k_eq * eps_l / 2, 'k:', label='previsione (9.11)')
    ax.set_xlabel(r'$\varepsilon$ [mm]'); ax.set_ylabel('$f_n$ a regime [N]'); ax.legend(); ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout(); plt.savefig('forza_tolleranza.png', dpi=300, bbox_inches='tight')
    plt.show()