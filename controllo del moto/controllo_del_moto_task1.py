"""
Controllo del moto - Task 1 (Cap. 8): PD decentralizzato, PD + gravità, CTC sul robot simulato
(B, C, Fv, g della Sez. 7: eq. 7.10 / 7.13, parametri di Tabella 7.1).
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
# IMPOSTAZIONE DELLA SIMULAZIONE (Sez. 8.1)
# =====================================================================
DT = 0.005                 # passo = periodo di campionamento del controllore
T_END = 7.6
T_REACH = 1.6              # durata del raggiungimento
TAU_MAX = 50.0             # coppia di progetto [N m] (Cap. 5): si verifica a posteriori
M_LOAD = m_g               # Task 1: nessuno shaker (mp = 0); la pinza è inclusa come nel Cap. 7

# Guadagni (Tabella 8.1)
GAINS = {
    'PD_dec': (100.0, 20.0),   # kP, kD uguali su tutti i giunti
    'PD_g':   (400.0, 40.0),
    'CTC':    (400.0, 40.0),   # omega_n = 20 rad/s, zeta = 1
}

# Integrazione del robot simulato:
#  'ch8'      = Eulero semi-implicito esplicito (eq. 8.2), come nel testo
#  'implicit' = per i soli PD, parte lineare (rigidezza e smorzamento) trattata implicitamente.
# Con le inerzie reali dei giunti distali (B_77 ~ 2e-4 kg m^2) il passo esplicito diverge per i PD
# con questi guadagni (kD*dt/B >> 2), mentre il sistema continuo è stabile (eq. 8.7).
PD_INTEGRATION = 'implicit'

# =====================================================================
# RIFERIMENTI (q_d, q_d_dot, q_d_ddot)
# =====================================================================
# Posa di partenza = riposo del Cap. 7; posa di saluto = posa raggiunta dal CLIK del Task 1
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
# CLIK del Task 1 (Cap. 4/7): serve solo per ottenere la posa di saluto raggiunta
q = q_R_0.copy()
p_des, R_des = np.array([0.40, -0.20, 0.65]), np.eye(3)
K_clik = np.diag([15, 15, 15, 5, 5, 5])
for _ in range(3000):
    fr = compute_kinematics(q, T_0_R)
    p_e, R_e = fr[-1][0:3, 3], fr[-1][0:3, 0:3]
    e_p = p_des - p_e
    e_o = 0.5 * sum(np.cross(R_e[:, k], R_des[:, k]) for k in range(3))
    q_dot, _, _ = clik_step(q, q_R_0, None, T_0_R, e=np.concatenate((e_p, e_o)), K=K_clik)
    q = q + q_dot * dt
    if np.linalg.norm(e_p) < 5e-3 and np.linalg.norm(e_o) < 5e-3:
        break
q_saluto = q.copy()
print("Posa di saluto (rad):", np.round(q_saluto, 4))

time = np.arange(0, T_END + DT, DT)
N = len(time)
q_d = np.zeros((N, 7)); qd_dot = np.zeros((N, 7)); qd_ddot = np.zeros((N, 7))
A_w, f_w = np.radians(25), 0.5
w = 2 * np.pi * f_w

for i, t in enumerate(time):
    if t <= T_REACH:
        tau_n = t / T_REACH
        s = 10 * tau_n ** 3 - 15 * tau_n ** 4 + 6 * tau_n ** 5
        ds = (30 * tau_n ** 2 - 60 * tau_n ** 3 + 30 * tau_n ** 4) / T_REACH
        q_d[i] = q_R_0 + s * (q_saluto - q_R_0)
        qd_dot[i] = ds * (q_saluto - q_R_0)
    else:
        q_d[i] = q_saluto
        q_d[i, 4] += A_w * np.sin(w * (t - T_REACH))
        qd_dot[i, 4] = A_w * w * np.cos(w * (t - T_REACH))
# q_d_ddot: derivazione numerica (Sez. 7.3); per l'oscillazione del saluto, forma chiusa
qd_ddot = np.gradient(qd_dot, DT, axis=0)
wave = time > T_REACH
qd_ddot[wave] = 0.0
qd_ddot[wave, 4] = -A_w * w ** 2 * np.sin(w * (time[wave] - T_REACH))


# =====================================================================
# ROBOT SIMULATO E CONTROLLORI
# =====================================================================
def robot_model(q, qd):
    frames = compute_kinematics(q, T_0_R)
    B = compute_inertia_matrix(q, M_LOAD, T_0_R)
    C = coriolis_matrix(inertia_derivatives(q, M_LOAD, T_0_R), qd)
    g_q = gravity_torque(frames, M_LOAD)
    return B, C @ qd, g_q, frames


def simulate(ctrl):
    kp, kd = GAINS[ctrl]
    KP, KD = kp * np.eye(7), kd * np.eye(7)
    q, qd = q_R_0.copy(), np.zeros(7)
    q_h, e_h, tau_h, ep_h = [], [], [], []
    diverged_at = None
    for i in range(N):
        B, Cqd, g_q, frames = robot_model(q, qd)
        e, e_dot = q_d[i] - q, qd_dot[i] - qd

        if ctrl == 'PD_dec':
            tau = KP @ e + KD @ e_dot
        elif ctrl == 'PD_g':
            tau = g_q + KP @ e + KD @ e_dot
        else:  # CTC (eq. 8.10)
            tau = B @ (qd_ddot[i] + KD @ e_dot + KP @ e) + Cqd + Fv_ @ qd + g_q

        if ctrl != 'CTC' and PD_INTEGRATION == 'implicit':
            # (B/dt + KD + Fv + dt KP) qd+ = B qd/dt + KP e + KD qd_d - C qd - g + [g se compensata]
            rhs = B @ qd / DT + KP @ e + KD @ qd_dot[i] - Cqd - g_q + (g_q if ctrl == 'PD_g' else 0)
            qd_new = np.linalg.solve(B / DT + KD + Fv_ + DT * KP, rhs)
        else:
            q_ddot = np.linalg.solve(B, tau - Cqd - Fv_ @ qd - g_q)   # eq. (8.2)
            qd_new = qd + q_ddot * DT
        q_new = q + qd_new * DT

        q_h.append(q.copy()); e_h.append(e.copy()); tau_h.append(tau.copy())
        pe_d = compute_kinematics(q_d[i], T_0_R)[-1][0:3, 3]
        ep_h.append(np.linalg.norm(pe_d - frames[-1][0:3, 3]))

        q, qd = q_new, qd_new
        if not np.all(np.isfinite(q)) or np.abs(q).max() > 1e3:
            diverged_at = time[i]
            break
    n = len(q_h)
    pad = lambda a: np.vstack([np.array(a), np.full((N - n, 7), np.nan)]) if n < N else np.array(a)
    return {'q': pad(q_h), 'err': pad(e_h), 'tau': pad(tau_h),
            'ep': np.concatenate([ep_h, np.full(N - n, np.nan)]), 'diverged_at': diverged_at}


Fv_ = F_v

results = {}
for ctrl in ('PD_dec', 'PD_g', 'CTC'):
    print(f"Simulazione controllore: {ctrl} ...")
    results[ctrl] = simulate(ctrl)

# =====================================================================
# METRICHE (Sez. 8.1, eq. 8.3 e Tabella 8.2)
# =====================================================================
names = {'PD_dec': 'PD decentralizzato', 'PD_g': 'PD + gravità', 'CTC': 'CTC'}
print("\n=== TABELLA 8.2 (Task 1) ===")
rows = []
for ctrl, r in results.items():
    if r['diverged_at'] is not None:
        print(f"[{ctrl}] DIVERGE a t = {r['diverged_at']:.3f} s")
        rows.append(f"{names[ctrl]} & -- & -- & -- \\\\")
        continue
    nrm = np.linalg.norm(r['err'], axis=1)
    e_max = nrm.max()
    e_rms = np.sqrt(np.mean(nrm ** 2))        # (1/T) int ||e||^2 dt
    ep_max = np.nanmax(r['ep'])
    tau_peak = np.abs(r['tau']).max()
    print(f"[{ctrl}] max||e|| = {e_max:.4f} rad | RMS = {e_rms:.4f} rad | max||ep|| = {ep_max:.4f} m "
          f"| max|tau| = {tau_peak:.1f} N m" + ("  (> tau_max!)" if tau_peak > TAU_MAX else ""))
    rows.append(f"{names[ctrl]} & {e_max:.4f} & {e_rms:.4f} & {ep_max:.4f} \\\\")

ctc = results['CTC']
if ctc['diverged_at'] is None:
    idx_tr = int(round(T_REACH / DT))
    win = slice(idx_tr, idx_tr + int(0.5 / DT))
    print(f"\n[CTC] picco di errore q5 all'innesco del saluto: {np.max(np.abs(ctc['err'][win, 4])):.4f} rad")
    print("[CTC] errore massimo per giunto e_max,i [rad]:", np.round(np.abs(ctc['err']).max(axis=0), 4))

    # Confronto con la dinamica inversa del Cap. 7 sul riferimento (eq. 7.14), a transitorio esaurito
    tau_id = np.zeros((N, 7))
    for i in range(N):
        B_d, Cqd_d, g_d, _ = robot_model(q_d[i], qd_dot[i])
        tau_id[i] = B_d @ qd_ddot[i] + Cqd_d + Fv_ @ qd_dot[i] + g_d
    settle = time > 0.5
    # esclude la finestra di innesco del saluto (0.5 s dopo T_REACH)
    settle &= ~((time > T_REACH) & (time < T_REACH + 0.5))
    print(f"[CTC] max|tau_CTC - tau_ID| a regime (t>0.5 s, fuori dall'innesco): "
          f"{np.max(np.abs(ctc['tau'][settle] - tau_id[settle])):.3f} N m")

print("\nRighe LaTeX per la tabella 8.2:")
for row in rows:
    print(row)

# =====================================================================
# GRAFICI
# =====================================================================
colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

if ctc['diverged_at'] is None:
    fig1, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for i in range(7):
        # reale: continua, spessa e chiara; riferimento: tratteggiato sopra, così resta visibile
        axs[0].plot(time, ctc['q'][:, i], color=colors[i], linewidth=3.5, alpha=0.45, label=labels[i])
        axs[0].plot(time, q_d[:, i], color=colors[i], linestyle='--', linewidth=1.3)
        axs[1].plot(time, ctc['err'][:, i], color=colors[i])
        axs[2].plot(time, ctc['tau'][:, i], color=colors[i])
    axs[0].set_ylabel("Posizione [rad]")
    axs[0].set_title("(a) Traiettorie desiderate (tratteggiate) e reali (continue spesse)")
    axs[0].legend(loc='upper right', ncol=7, fontsize=8)
    axs[1].set_ylabel("Errore $e$ [rad]"); axs[1].set_title("(b) Errori di giunto")
    axs[2].set_ylabel(r"Coppia $\tau$ [Nm]"); axs[2].set_xlabel("Tempo [s]"); axs[2].set_title("(c) Coppie comandate")
    for ax in axs:
        ax.axvline(T_REACH, color='k', linestyle=':', alpha=0.5)
        ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("controllo_task1.png", dpi=300, bbox_inches='tight')

fig2, ax_comp = plt.subplots(figsize=(10, 5))
for ctrl, style, col in (('PD_dec', '-', 'r'), ('PD_g', '--', 'b'), ('CTC', '-', 'g')):
    if results[ctrl]['diverged_at'] is None:
        ax_comp.plot(time, np.linalg.norm(results[ctrl]['err'], axis=1), style, color=col, linewidth=2, label=names[ctrl])
ax_comp.set_yscale('log')
ax_comp.axvline(T_REACH, color='k', linestyle=':', alpha=0.5, label='Inizio saluto')
ax_comp.set_ylabel(r"Norma dell'errore $\|e(t)\|$ [rad]"); ax_comp.set_xlabel("Tempo [s]")
ax_comp.set_title("Confronto della norma dell'errore di giunto (scala logaritmica)")
ax_comp.grid(True, which="both", linestyle='--', alpha=0.6); ax_comp.legend()
plt.tight_layout()
plt.savefig("controllo_task1_confronto.png", dpi=300, bbox_inches='tight')
plt.show()