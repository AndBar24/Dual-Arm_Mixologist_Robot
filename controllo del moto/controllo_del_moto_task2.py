"""
Controllo del moto - Task 2 (Cap. 8): presa bimanuale, sollevamento e shaking.
Robot simulato = eq. 7.10 / 7.13 (B, C, Fv, g) con parametri di Tabella 7.1, due bracci indipendenti.
Riferimenti = CLIK con anticipo (eq. 4.22) sulla legge di moto della terna oggetto (eq. 4.23-4.26).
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
# IMPOSTAZIONE (Sez. 8.1 e 4.3)
# =====================================================================
DT = 0.005                  # = periodo di campionamento = passo del CLIK di tracking (Delta t_track)
T_END = 3.0
T_LIFT, Z_LIFT = 1.0, 0.55  # sollevamento
A_S, F_S = 0.10, 2.0        # shaking: ampiezza [m] lungo la diagonale a 45 gradi, frequenza [Hz]
M_LOAD = m_g + m_sh_full / 2.0   # per braccio: metà shaker pieno (m_p = m_s/2) + pinza, come nel Cap. 7
TAU_MAX = 50.0
SKIP_ONSET = 0.05           # finestra |t - T_LIFT| < SKIP_ONSET esclusa dalla "coppia a regime"
EXCLUDE_ONSET_IN_TABLE = True

GAINS = {'PD_dec': (100.0, 20.0), 'CTC': (400.0, 40.0)}
PD_INTEGRATION = 'implicit'  # vedi Task 1: con le inerzie reali il passo esplicito diverge per i PD

# Pose di presa (Sez. 4.3.1, gradi)
Q_L_PRESA = np.radians([-163.49, -115.50, -82.54, -105.18, -140.30, -0.33, 166.85])
Q_R_PRESA = np.radians([-102.47, -158.37, -135.46, -105.46, -121.16, -67.64, -147.09])
T_0_L = np.eye(4); T_0_L[0:3, 3] = [0, y_offset, z_offset]

time = np.arange(0, T_END + DT / 2, DT)
N = len(time)
U_DIR = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4)])


def object_motion(t):
    """Spostamento della terna oggetto rispetto alla presa e sua velocità (eq. 4.23-4.26)."""
    if t <= T_LIFT:
        tn = t / T_LIFT
        s = 10 * tn ** 3 - 15 * tn ** 4 + 6 * tn ** 5
        ds = (30 * tn ** 2 - 60 * tn ** 3 + 30 * tn ** 4) / T_LIFT
        return np.array([0, 0, Z_LIFT * s]), np.array([0, 0, Z_LIFT * ds])
    tp = t - T_LIFT
    dp = np.array([0, 0, Z_LIFT]) + A_S * np.sin(2 * np.pi * F_S * tp) * U_DIR
    v = 2 * np.pi * F_S * A_S * np.cos(2 * np.pi * F_S * tp) * U_DIR
    return dp, v


def make_reference(q0, T_base):
    """CLIK con anticipo (eq. 4.22): q_dot = J#(x_S_dot + K e) + (I - J# J) k_n (q(0) - q)."""
    f0 = compute_kinematics(q0, T_base)[-1]
    p0, R0 = f0[0:3, 3].copy(), f0[0:3, 0:3].copy()
    K = np.diag([15, 15, 15, 5, 5, 5]); k_dls, k_n = 0.03, 0.5
    q = q0.copy()
    q_l, qd_l = [], []
    for t in time:
        dp, v = object_motion(t)
        fr = compute_kinematics(q, T_base)
        J = compute_jacobian(fr)
        p_e, R_e = fr[-1][0:3, 3], fr[-1][0:3, 0:3]
        e_p = (p0 + dp) - p_e
        e_o = 0.5 * sum(np.cross(R_e[:, k], R0[:, k]) for k in range(3))
        J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
        q_dot = J_dls @ (np.concatenate([v, np.zeros(3)]) + K @ np.concatenate([e_p, e_o])) \
                + (np.eye(7) - J_dls @ J) @ (k_n * (q0 - q))
        q_l.append(q.copy()); qd_l.append(q_dot)
        q = q + q_dot * DT
    q_d, qd_dot = np.array(q_l), np.array(qd_l)
    return q_d, qd_dot, np.gradient(qd_dot, DT, axis=0)


Fv_ = F_v


def robot_model(q, qd, T_base):
    frames = compute_kinematics(q, T_base)
    B = compute_inertia_matrix(q, M_LOAD, T_base)
    C = coriolis_matrix(inertia_derivatives(q, M_LOAD, T_base), qd)
    return B, C @ qd, gravity_torque(frames, M_LOAD), frames


def simulate(ctrl, kp, kd, ref, T_base):
    q_d, qd_dot, qd_ddot = ref
    KP, KD = kp * np.eye(7), kd * np.eye(7)
    q, qd = q_d[0].copy(), np.zeros(7)
    q_h, e_h, tau_h, pe_h = [], [], [], []
    for i in range(N):
        B, Cqd, g_q, frames = robot_model(q, qd, T_base)
        e, e_dot = q_d[i] - q, qd_dot[i] - qd
        if ctrl == 'CTC':
            tau = B @ (qd_ddot[i] + KD @ e_dot + KP @ e) + Cqd + Fv_ @ qd + g_q
            q_ddot = np.linalg.solve(B, tau - Cqd - Fv_ @ qd - g_q)
            qd_new = qd + q_ddot * DT
        else:  # PD decentralizzato
            tau = KP @ e + KD @ e_dot
            if PD_INTEGRATION == 'implicit':
                rhs = B @ qd / DT + KP @ e + KD @ qd_dot[i] - Cqd - g_q
                qd_new = np.linalg.solve(B / DT + KD + Fv_ + DT * KP, rhs)
            else:
                qd_new = qd + np.linalg.solve(B, tau - Cqd - Fv_ @ qd - g_q) * DT
        q_h.append(q.copy()); e_h.append(e.copy()); tau_h.append(tau.copy()); pe_h.append(frames[-1][0:3, 3].copy())
        q, qd = q + qd_new * DT, qd_new
    return {'q': np.array(q_h), 'err': np.array(e_h), 'tau': np.array(tau_h), 'pe': np.array(pe_h)}


def hand_positions(q_hist, T_base):
    return np.array([compute_kinematics(q, T_base)[-1][0:3, 3] for q in q_hist])


# --- riferimenti dei due bracci (eq. 4.22) ---
print("Riferimenti CLIK (eq. 4.22) ...")
ref_L = make_reference(Q_L_PRESA, T_0_L)
ref_R = make_reference(Q_R_PRESA, T_0_R)
pd_L, pd_R = hand_positions(ref_L[0], T_0_L), hand_positions(ref_R[0], T_0_R)   # p_e,d(t) = p_e(q_d)
d0 = np.linalg.norm(pd_L[0] - pd_R[0])
dd_kin = np.linalg.norm(pd_L - pd_R, axis=1) - d0
print(f"d0 = {d0:.5f} m | scostamento cinematico max|dd| = {np.abs(dd_kin).max():.2e} m ({100*np.abs(dd_kin).max()/d0:.2f} %)")

res = {}
def run(ctrl, kp, kd):
    key = (ctrl, kp, kd)
    if key not in res:
        print(f"  simulazione {ctrl} (kP={kp:g}, kD={kd:g}) ...")
        res[key] = {'L': simulate(ctrl, kp, kd, ref_L, T_0_L), 'R': simulate(ctrl, kp, kd, ref_R, T_0_R)}
    return res[key]

print("Controllori ...")
ctc = run('CTC', *GAINS['CTC'])
pdd = run('PD_dec', *GAINS['PD_dec'])


def hand_metrics(r):
    ep_L = np.linalg.norm(pd_L - r['L']['pe'], axis=1)
    ep_R = np.linalg.norm(pd_R - r['R']['pe'], axis=1)
    dd = np.linalg.norm(r['L']['pe'] - r['R']['pe'], axis=1) - d0
    return ep_L, ep_R, dd


onset = np.abs(time - T_LIFT) < SKIP_ONSET
def tau_max(r, excl):
    sel = ~onset if excl else np.ones(N, bool)
    return max(np.abs(r['L']['tau'][sel]).max(), np.abs(r['R']['tau'][sel]).max())


# =====================================================================
# METRICHE
# =====================================================================
ep_L, ep_R, dd = hand_metrics(ctc)
lift, shake = time <= T_LIFT, time > T_LIFT
print("\n=== TASK 2 - CTC ===")
print(f"max||ep|| sollevamento: sx {ep_L[lift].max():.2e} m, dx {ep_R[lift].max():.2e} m")
print(f"max||ep|| shaking     : sx {ep_L[shake].max():.2e} m, dx {ep_R[shake].max():.2e} m")
print(f"max|Delta d| = {np.abs(dd).max():.4f} m = {100*np.abs(dd).max()/d0:.2f} % di d0 (cinematico: {100*np.abs(dd_kin).max()/d0:.2f} %)")
print("e_max,i sx [rad]:", np.round(np.abs(ctc['L']['err']).max(axis=0), 4))
print("e_max,i dx [rad]:", np.round(np.abs(ctc['R']['err']).max(axis=0), 4))
k_on = int(round(T_LIFT / DT))
print(f"max|tau| CTC: completo {tau_max(ctc, False):.1f} N m | escluso l'innesco (|t-1|<{SKIP_ONSET} s) {tau_max(ctc, True):.1f} N m")

# confronto con la dinamica inversa sul riferimento (eq. 7.14), a transitorio esaurito (t > 1.5 s)
tau_id = np.zeros((N, 7))
for i in range(N):
    B_d, C_d, g_d, _ = robot_model(ref_R[0][i], ref_R[1][i], T_0_R)
    tau_id[i] = B_d @ ref_R[2][i] + C_d + Fv_ @ ref_R[1][i] + g_d
sel = time > 1.5
print(f"max|tau_CTC - tau_ID| braccio dx, t>1.5 s: {np.abs(ctc['R']['tau'][sel] - tau_id[sel]).max():.3f} N m")

epL_p, epR_p, dd_p = hand_metrics(pdd)
print("\n=== TABELLA 8.3 ===")
rows = []
for name, r, a, b, c in (('PD decentralizzato', pdd, epL_p, epR_p, dd_p), ('CTC', ctc, ep_L, ep_R, dd)):
    tm = tau_max(r, EXCLUDE_ONSET_IN_TABLE)
    print(f"{name}: max||ep|| sx {a.max():.5f} dx {b.max():.5f} | max|dd| {np.abs(c).max():.5f} | max|tau| {tm:.2f} "
          f"(completo {tau_max(r, False):.2f})")
    rows.append(f"{name} & {a.max():.5f} & {b.max():.5f} & {np.abs(c).max():.5f} & {tm:.2f} \\\\")
print("Righe LaTeX:"); [print(r) for r in rows]

# giunto più sollecitato (braccio destro, a regime) per il confronto grafico
tau_ss = np.abs(ctc['R']['tau'][~onset & shake])
joint = int(np.argmax(tau_ss.max(axis=0)))
print(f"giunto più sollecitato (dx, shaking): q_{joint + 1}")

# =====================================================================
# SCELTA DEI GUADAGNI
# =====================================================================
print("\nScelta dei guadagni ...")
wn_list = [10, 20, 40, 80]
sweep = []
for wn in wn_list:
    r = run('CTC', float(wn) ** 2, 2.0 * wn)
    e_rms = max(np.sqrt(np.mean(np.sum(r[a]['err'][shake] ** 2, axis=1))) for a in ('L', 'R'))
    sweep.append((wn, e_rms, tau_max(r, False), tau_max(r, True)))
    print(f"wn = {wn:3d}: e_rms(shaking) = {e_rms:.2e} rad | max|tau| = {sweep[-1][2]:.1f} N m (a regime {sweep[-1][3]:.1f})")

# =====================================================================
# GRAFICI
# =====================================================================
colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for j in range(7):
    ax1.plot(time, ctc['L']['err'][:, j], color=colors[j], label=labels[j])
    ax2.plot(time, ctc['R']['err'][:, j], color=colors[j])
ax1.set_title("(a) Errori di giunto - Braccio Sinistro (Task 2)"); ax2.set_title("(b) Errori di giunto - Braccio Destro (Task 2)")
for ax in (ax1, ax2):
    ax.axvline(T_LIFT, color='k', linestyle=':', alpha=0.6); ax.set_ylabel("Errore $e$ [rad]"); ax.grid(True, linestyle='--', alpha=0.6)
ax2.set_xlabel("Tempo [s]")
ax1.legend(loc='upper right', ncol=7, fontsize=8)
plt.tight_layout(); plt.savefig("controllo_task2.png", dpi=300, bbox_inches='tight')

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(time, ep_L, label='mano sinistra'); ax1.plot(time, ep_R, label='mano destra')
ax1.set_ylabel(r"$\|e_p\|$ [m]"); ax1.set_title("(a) Errore di posizione delle due mani"); ax1.legend()
ax2.plot(time, dd, 'r-', label='con controllo (CTC)'); ax2.plot(time, dd_kin, 'k--', alpha=0.7, label='solo cinematica')
ax2.set_ylabel(r"$\Delta d(t)$ [m]"); ax2.set_xlabel("Tempo [s]")
ax2.set_title("(b) Variazione della distanza tra le mani rispetto al valore nominale"); ax2.legend()
for ax in (ax1, ax2):
    ax.axvline(T_LIFT, color='k', linestyle=':', alpha=0.6); ax.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout(); plt.savefig("controllo_task2_vincolo.png", dpi=300, bbox_inches='tight')

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(time[shake], epR_p[shake], 'r-', label='PD decentralizzato'); ax1.plot(time[shake], ep_R[shake], 'g-', label='CTC')
ax1.set_ylabel(r"$\|e_p\|$ [m]"); ax1.set_title("(a) Errore di posizione della mano destra"); ax1.legend()
ax2.plot(time[shake], pdd['R']['tau'][shake, joint], 'r-', label='PD decentralizzato')
ax2.plot(time[shake], ctc['R']['tau'][shake, joint], 'g-', label='CTC')
ax2.set_ylabel(r"Coppia $\tau$ [Nm]"); ax2.set_xlabel("Tempo [s]")
ax2.set_title(f"(b) Coppia del giunto più sollecitato ($q_{joint + 1}$, braccio destro)"); ax2.legend()
for ax in (ax1, ax2): ax.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout(); plt.savefig("controllo_task2_confronto.png", dpi=300, bbox_inches='tight')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
wn_a = [x[0] for x in sweep]
ax1.loglog(wn_a, [x[1] for x in sweep], 'o-')
ax1.set_xlabel(r"$\omega_n$ [rad/s]"); ax1.set_ylabel(r"Errore efficace $e_{rms}$ [rad]"); ax1.set_title("(a) Errore efficace (shaking)")
ax2.semilogx(wn_a, [x[2] for x in sweep], 'o-', label='massimo assoluto')
ax2.semilogx(wn_a, [x[3] for x in sweep], 's--', label='escluso l\'innesco')
ax2.axhline(TAU_MAX, color='gray', linestyle=':'); ax2.set_xlabel(r"$\omega_n$ [rad/s]"); ax2.set_ylabel(r"$\max_j|\tau_j|$ [N m]")
ax2.set_title("(b) Coppia massima"); ax2.legend()
for ax in (ax1, ax2): ax.grid(True, which='both', linestyle='--', alpha=0.6)
plt.tight_layout(); plt.savefig("controllo_guadagni.png", dpi=300, bbox_inches='tight')
plt.show()