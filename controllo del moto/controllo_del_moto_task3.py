"""
Controllo del moto - Task 3 (Cap. 8): versamento del cocktail con il braccio destro.
Robot simulato = eq. 7.10 / 7.13 (B, C, Fv, g) con parametri di Tabella 7.1 e massa variabile dello shaker.
Riferimenti = CLIK con anticipo e correzione di orientamento (eq. 4.43) sulla traiettoria della bocca (4.32-4.36).
Tre versioni del CTC: stima del carico fissa (pieno), fissa (vuoto), aggiornata.
"""
import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# PARAMETRI
# =====================================================================
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
y_offset, z_offset = 0.45, 0.05
g_acc = 9.81
m_g = 0.30  # pinza
m_sh_full, m_sh_empty = 0.60, 0.30
m_liq = m_sh_full - m_sh_empty
d_C = 0.025
F_v = np.diag([0.05] * 7)  # attrito viscoso
dt = 0.01

# Se True, la tabella delle coppie massime esclude i transitori da discontinuità di velocità:
#  - Task 1: raggiungimento, t < T_SKIP_T1 (scatto iniziale del CLIK proporzionale)
#  - Task 2: finestra |t - 1.0| < T_SKIP_T2 (inizio dello shaking, salto di velocità)
EXCLUDE_TRANSIENT_T1 = True
EXCLUDE_TRANSIENT_T2 = True
T_SKIP_T1 = 0.3
T_SKIP_T2 = 0.05

# Saluto (Task 1): False = q5 = q5_bar + A sin(2 pi f t), come in eq. (7.16) della tesi (parte con
# velocità non nulla -> picco all'istante di transizione); True = inviluppo quintico sull'ampiezza.
WAVE_RAMP = False

r_m = 0.04
link_params = [
    # tipo,  massa [kg], lunghezza [m], raggio [m]
    ('cyl', 1.2, d1, 0.04),
    ('sph', 0.6, 0.0, r_m),
    ('cyl', 1.8, d3, 0.04),
    ('sph', 0.6, 0.0, r_m),
    ('cyl', 1.2, d5, 0.04),
    ('sph', 0.4, 0.0, r_m),
    ('cyl', 0.5, d7, 0.03),
]
m_links = [p[1] for p in link_params]

T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]
T_0_L = np.eye(4)
T_0_L[0:3, 3] = [0, y_offset, z_offset]


# =====================================================================
# CINEMATICA E DINAMICA
# =====================================================================
def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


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
        z_i, p_i = frames[i][0:3, 2], frames[i][0:3, 3]
        J[0:3, i] = np.cross(z_i, p_e - p_i)
        J[3:6, i] = z_i
    return J


def link_coms(frames):
    """Baricentro del link i: punto medio tra O_{i-1} e O_i."""
    return [0.5 * (frames[i - 1][0:3, 3] + frames[i][0:3, 3]) for i in range(1, 8)]


def link_inertia_tensor(kind, m, length, r):
    if kind == 'cyl':
        I_ax = 0.5 * m * r ** 2
        I_tr = m / 12.0 * (3 * r ** 2 + length ** 2)
        return np.diag([I_tr, I_tr, I_ax])
    return (2.0 / 5.0) * m * r ** 2 * np.eye(3)


def _jacobians_link(frames, i, p_li):
    """J_P, J_O del baricentro del link i (1..7): dipendono dai giunti 1..i."""
    Z = np.array([frames[j][0:3, 2] for j in range(i)])
    P = np.array([frames[j][0:3, 3] for j in range(i)])
    J_P = np.zeros((3, 7))
    J_O = np.zeros((3, 7))
    J_P[:, :i] = np.cross(Z, p_li - P).T
    J_O[:, :i] = Z.T
    return J_P, J_O


def compute_inertia_matrix(q, m_load, T_base):
    """B(q) = sum_i [m_i J_P^T J_P + J_O^T R_i I_i R_i^T J_O] + m_load J_P_e^T J_P_e"""
    frames = compute_kinematics(q, T_base)
    coms = link_coms(frames)
    B = np.zeros((7, 7))
    for i in range(1, 8):
        kind, m, length, r = link_params[i - 1]
        R_i = frames[i - 1][0:3, 0:3]
        I_i = link_inertia_tensor(kind, m, length, r)
        J_P, J_O = _jacobians_link(frames, i, coms[i - 1])
        B += m * J_P.T @ J_P + J_O.T @ (R_i @ I_i @ R_i.T) @ J_O
    J_e = compute_jacobian(frames)
    B += m_load * J_e[0:3].T @ J_e[0:3]
    return B


def inertia_derivatives(q, m_load, T_base, h=1e-6):
    dB = np.zeros((7, 7, 7))  # [k, i, j] = dB_ij / dq_k
    for k in range(7):
        dq = np.zeros(7)
        dq[k] = h
        dB[k] = (compute_inertia_matrix(q + dq, m_load, T_base) - compute_inertia_matrix(q - dq, m_load, T_base)) / (2 * h)
    return dB


def coriolis_matrix(dB, q_dot):
    """c_ijk = 1/2 (dB_ij/dq_k + dB_ik/dq_j - dB_jk/dq_i);  C_ij = sum_k c_ijk q_dot_k."""
    # dB[k, i, j] = dB_ij/dq_k  ->  termini riordinati come [i, j, k]
    c = 0.5 * (np.einsum('kij->ijk', dB) + np.einsum('jik->ijk', dB) - dB)
    return np.einsum('ijk,k->ij', c, q_dot)


def gravity_torque(frames, m_load, wrench_moment=0.0):
    """g(q) = dU/dq: gravità dei link (baricentri) + carico all'end effector (+ momento opzionale su Mx)."""
    coms = link_coms(frames)
    tau = np.zeros(7)
    for i in range(1, 8):
        J_P, _ = _jacobians_link(frames, i, coms[i - 1])
        tau += J_P.T @ np.array([0, 0, m_links[i - 1] * g_acc])
    J = compute_jacobian(frames)
    wrench = np.array([0, 0, m_load * g_acc, wrench_moment, 0, 0])
    tau += J.T @ wrench
    return tau


def potential_energy(frames, m_load):
    U = sum(m_links[i] * g_acc * c[2] for i, c in enumerate(link_coms(frames)))
    return U + m_load * g_acc * frames[-1][2, 3]


def sigma_poly(tau):
    if tau <= 0: return 0.0
    if tau >= 1: return 1.0
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def d_sigma_poly(tau):
    if tau <= 0 or tau >= 1: return 0.0
    return 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4


def clik_step(q, q_ref, v_cart, T_base, k_n=0.5, k_dls=0.03, e=None, K=None):
    frames = compute_kinematics(q, T_base)
    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    cmd = v_cart if e is None else K @ e
    return J_dls @ cmd + (np.eye(7) - J_dls @ J) @ (k_n * (q_ref - q)), J, frames



# =====================================================================
# IMPOSTAZIONE (Sez. 8.1 e 4.4)
# =====================================================================
DT = 0.005
T_END = 9.5
TAU_MAX = 50.0
KP_CTC, KD_CTC = 400.0, 40.0
R_S = 0.04                 # raggio dello shaker
R_G = 0.04                 # raggio d'imboccatura del bicchiere
D_M = np.array([0, 0, 0.10])               # bocca nel sistema {S}
P_G = np.array([0.40, -0.20, 0.0])         # posizione del bicchiere
P_M0 = np.array([0.30, 0.0, 0.65])         # bocca alla fine del Task 2
P_POUR = P_G + np.array([0, 0, 0.10 + 0.08])
THETA_MAX = np.radians(100)
P_SE_R = np.array([0, -R_S, 0])            # mano destra nel sistema {S} (presa)
R_SE_R = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])  # n = (-1,0,0), s = (0,0,1), a = (0,1,0)
# Configurazione finale del Task 2 (braccio destro): partenza del Task 3
Q_R_START = np.array([-2.425637, -1.419111, -3.138401, -1.275871, -2.281310, -1.479190, -1.679364])
Fv_ = F_v

time = np.arange(0, T_END + DT / 2, DT)
N = len(time)


def Rx(th):
    c, s_ = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def task3_motion(t):
    """p_M, p_M_dot, theta, theta_dot, m_s (shaker) per i quattro tratti (Sez. 4.4.1 e eq. massa variabile)."""
    if t <= 2.0:
        tn = t / 2.0
        return P_M0 + sigma_poly(tn) * (P_POUR - P_M0), d_sigma_poly(tn) / 2.0 * (P_POUR - P_M0), 0.0, 0.0, m_sh_full
    if t <= 5.0:
        tn = (t - 2.0) / 3.0
        return P_POUR, np.zeros(3), THETA_MAX * sigma_poly(tn), THETA_MAX * d_sigma_poly(tn) / 3.0, m_sh_full
    if t <= 6.5:
        tn = (t - 5.0) / 1.5
        return P_POUR, np.zeros(3), THETA_MAX, 0.0, m_sh_empty + m_liq * (1 - sigma_poly(tn))
    tn = (t - 6.5) / 3.0
    return P_POUR, np.zeros(3), THETA_MAX * (1 - sigma_poly(tn)), -THETA_MAX * d_sigma_poly(tn) / 3.0, m_sh_empty


def hand_reference(t):
    """Posa e velocità desiderate della mano (eq. 4.31, 4.32, 4.35, 4.36)."""
    p_M, v_M, th, th_dot, m_s = task3_motion(t)
    RS = Rx(th)
    w_S = np.array([th_dot, 0, 0])
    p_S = p_M - RS @ D_M
    v_S = v_M - np.cross(w_S, RS @ D_M)
    p_e = p_S + RS @ P_SE_R
    v_e = v_S + np.cross(w_S, RS @ P_SE_R)
    return p_e, RS @ R_SE_R, v_e, w_S, th, m_s


def make_reference():
    """CLIK eq. (4.43): q_dot = J#[p_dot_des + KP e_p; L^-1 (L^T w_des + KO e_o)] + (I - J# J) kn (q(0) - q)."""
    K_P, K_O, k_dls, k_n = 15.0, 5.0, 0.03, 0.5
    q = Q_R_START.copy()
    q_l, qd_l = [], []
    for t in time:
        p_d, R_d, v_d, w_d, _, _ = hand_reference(t)
        fr = compute_kinematics(q, T_0_R)
        J = compute_jacobian(fr)
        p_e, R_e = fr[-1][0:3, 3], fr[-1][0:3, 0:3]
        e_p = p_d - p_e
        e_o = 0.5 * sum(np.cross(R_e[:, k], R_d[:, k]) for k in range(3))
        L = -0.5 * sum(skew(R_d[:, k]) @ skew(R_e[:, k]) for k in range(3))
        w_e = np.linalg.solve(L, L.T @ w_d + K_O * e_o)
        J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
        q_dot = J_dls @ np.concatenate([v_d + K_P * e_p, w_e]) + (np.eye(7) - J_dls @ J) @ (k_n * (Q_R_START - q))
        q_l.append(q.copy()); qd_l.append(q_dot)
        q = q + q_dot * DT
    q_d, qd_dot = np.array(q_l), np.array(qd_l)
    return q_d, qd_dot, np.gradient(qd_dot, DT, axis=0)


def payload_moment(m_s, th):
    return m_s * g_acc * (0.04 * np.cos(th) - d_C * np.sin(th))


def robot_model(q, qd, m_s, th):
    m_load = m_g + m_s
    frames = compute_kinematics(q, T_0_R)
    B = compute_inertia_matrix(q, m_load, T_0_R)
    C = coriolis_matrix(inertia_derivatives(q, m_load, T_0_R), qd)
    return B, C @ qd, gravity_torque(frames, m_load, payload_moment(m_s, th)), frames


def mouth_position(q):
    """Posizione effettiva della bocca dalla posa effettiva della mano: p_M = p_S + R_S d_M."""
    fr = compute_kinematics(q, T_0_R)[-1]
    R_S = fr[0:3, 0:3] @ R_SE_R.T
    p_S = fr[0:3, 3] - R_S @ P_SE_R
    return p_S + R_S @ D_M


print("Riferimento CLIK (eq. 4.43) ...")
q_d, qd_dot, qd_ddot = make_reference()
ms_true = np.array([task3_motion(t)[4] for t in time])
theta_ref = np.array([task3_motion(t)[2] for t in time])
pe_d = np.array([compute_kinematics(q, T_0_R)[-1][0:3, 3] for q in q_d])
pM_ref = np.array([mouth_position(q) for q in q_d])
after = time >= 2.0                                    # bocca ferma sopra il bicchiere
dM_kin = np.linalg.norm((pM_ref - P_G)[:, :2], axis=1)
print(f"scostamento laterale della bocca nei soli riferimenti (t >= 2 s): max {dM_kin[after].max():.2e} m")


def simulate(version):
    est = {'pieno': lambda m: m_sh_full, 'vuoto': lambda m: m_sh_empty, 'aggiornato': lambda m: m}[version]
    KP, KD = KP_CTC * np.eye(7), KD_CTC * np.eye(7)
    q, qd = q_d[0].copy(), np.zeros(7)
    q_h, e_h, tau_h = [], [], []
    for i in range(N):
        th, m_true = theta_ref[i], ms_true[i]
        Bt, Ct, gt, _ = robot_model(q, qd, m_true, th)           # robot reale
        if version == 'aggiornato':
            Bh, Ch, gh = Bt, Ct, gt
        else:
            Bh, Ch, gh, _ = robot_model(q, qd, est(m_true), th)  # modello del controllore
        e, e_dot = q_d[i] - q, qd_dot[i] - qd
        tau = Bh @ (qd_ddot[i] + KD @ e_dot + KP @ e) + Ch + Fv_ @ qd + gh
        q_ddot = np.linalg.solve(Bt, tau - Ct - Fv_ @ qd - gt)
        qd_new = qd + q_ddot * DT
        q_h.append(q.copy()); e_h.append(e.copy()); tau_h.append(tau.copy())
        q, qd = q + qd_new * DT, qd_new
    return {'q': np.array(q_h), 'err': np.array(e_h), 'tau': np.array(tau_h)}


res = {}
for v in ('aggiornato', 'pieno', 'vuoto'):
    print(f"Simulazione CTC, stima del carico: {v} ...")
    r = simulate(v)
    r['ep'] = np.linalg.norm(pe_d - np.array([compute_kinematics(q, T_0_R)[-1][0:3, 3] for q in r['q']]), axis=1)
    r['dM'] = np.linalg.norm((np.array([mouth_position(q) for q in r['q']]) - P_G)[:, :2], axis=1)
    res[v] = r

# =====================================================================
# METRICHE (Tabella 8.4)
# =====================================================================
print("\n=== TASK 3 - effetto della stima del carico ===")
rows = []
names = {'pieno': 'Fisso pieno', 'vuoto': 'Fisso vuoto', 'aggiornato': 'Aggiornato'}
for v in ('pieno', 'vuoto', 'aggiornato'):
    r = res[v]
    e_j, e_p, d_M = np.abs(r['err']).max(), r['ep'].max(), r['dM'][after].max()
    print(f"{names[v]:12s}: max|e_j| = {e_j:.4f} rad | max||ep|| = {e_p:.4f} m | max dM = {d_M:.4f} m | "
          f"max|tau| = {np.abs(r['tau']).max():.1f} N m")
    rows.append(f"{names[v]} & {e_j:.4f} & {e_p:.4f} & {d_M:.4f} \\\\")
print("Righe LaTeX:"); [print(x) for x in rows]
rc = res['aggiornato']
print("e_max,i [rad] (aggiornato):", np.round(np.abs(rc['err']).max(axis=0), 4))
for a, b, nm in ((0, 2, 'avvicinamento'), (2, 5, 'inclinazione'), (5, 6.5, 'versamento'), (6.5, 9.5, 'raddrizzamento')):
    sel = (time >= a) & (time <= b)
    print(f"  {nm:15s}: max||ep|| = {rc['ep'][sel].max():.4f} m, max|tau| = {np.abs(rc['tau'][sel]).max():.1f} N m")

# =====================================================================
# GRAFICI
# =====================================================================
colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]
phases = ((0, 2.0, 'lightblue', 'Avvicinamento'), (2.0, 5.0, 'lightgreen', 'Inclinazione'),
          (5.0, 6.5, 'lightcoral', 'Versamento'), (6.5, 9.5, 'lightgoldenrodyellow', 'Raddrizzamento'))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for j in range(7):
    ax1.plot(time, rc['err'][:, j], color=colors[j], label=labels[j])
    ax2.plot(time, rc['tau'][:, j], color=colors[j])
for ax in (ax1, ax2):
    for a, b, c, lab in phases:
        ax.axvspan(a, b, color=c, alpha=0.3, label=lab if ax is ax1 else None)
    ax.grid(True, linestyle='--', alpha=0.6)
ax1.set_ylabel("Errore $e$ [rad]"); ax1.set_title("(a) Errori di giunto - Braccio destro (Task 3)")
ax2.set_ylabel(r"Coppia $\tau$ [Nm]"); ax2.set_xlabel("Tempo [s]"); ax2.set_title("(b) Coppie comandate")
ax1.legend(loc='upper right', ncol=4, fontsize=8)
plt.tight_layout(); plt.savefig("controllo_task3.png", dpi=300, bbox_inches='tight')

joint = int(np.argmax(np.abs(res['pieno']['err']).max(axis=0)))
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
ax1.plot(time, ms_true, 'k-', linewidth=2.5, label='reale')
ax1.plot(time, np.full(N, m_sh_full), 'b--', label='stima fissa (pieno)')
ax1.plot(time, np.full(N, m_sh_empty), 'g--', label='stima fissa (vuoto)')
ax1.plot(time, ms_true, 'r:', linewidth=2, label='stima aggiornata')
ax1.set_ylabel(r"Massa dello shaker [kg]"); ax1.set_title("(a) Massa reale e masse stimate"); ax1.legend(fontsize=8)
for v, st, col in (('pieno', '--', 'b'), ('vuoto', '--', 'g'), ('aggiornato', '-', 'r')):
    ax2.plot(time, res[v]['err'][:, joint], st, color=col, label=names[v])
    ax3.plot(time[after], res[v]['dM'][after], st, color=col, label=names[v])
ax2.set_ylabel("Errore [rad]"); ax2.set_title(f"(b) Errore del giunto più sollecitato ($q_{joint + 1}$)"); ax2.legend(fontsize=8)
ax3.axhline(R_G, color='k', linestyle=':', label=r'$r_g$'); ax3.set_yscale('log')
ax3.set_ylabel(r"$\delta_M$ [m]"); ax3.set_xlabel("Tempo [s]"); ax3.set_title("(c) Scostamento laterale della bocca"); ax3.legend(fontsize=8)
for ax in (ax1, ax2, ax3):
    ax.axvspan(5.0, 6.5, color='lightcoral', alpha=0.25); ax.grid(True, which='both', linestyle='--', alpha=0.6)
plt.tight_layout(); plt.savefig("controllo_task3_payload.png", dpi=300, bbox_inches='tight')
plt.show()