"""
Dinamica completa del braccio destro sulle traiettorie REALI dei tre task.

Modello:  tau = B(q) q_ddot + C(q, q_dot) q_dot + F_v q_dot + g(q)   (gravità di link e carico)
- B(q): eq. 7.7 + eq. 7.13 della tesi (link = cilindri/sfere della Tabella 7.1; carico puntiforme in p_e)
- C(q, q_dot): simboli di Christoffel da dB/dq (differenze finite centrali)
Produce: verifiche su B, residuo del bilancio di potenza (Task 2) e tabelle LaTeX.
Le coppie massime in tabella ESCLUDONO i picchi da discontinuità di velocità (vedi EXCLUDE_TRANSIENTS).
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

# Se True, la tabella delle coppie massime esclude i picchi numerici da discontinuità di velocità
# (Task 1: t < T_SKIP_T1, scatto iniziale del CLIK; Task 2: finestra |t - 1.0| < T_SKIP_T2, inizio shaking).
EXCLUDE_TRANSIENTS = True
T_SKIP_T1 = 0.3
T_SKIP_T2 = 0.05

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


def compute_kinematics(q, T_base=T_0_R):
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


def compute_inertia_matrix(q, m_load):
    """B(q) = sum_i [m_i J_P^T J_P + J_O^T R_i I_i R_i^T J_O] + m_load J_P_e^T J_P_e"""
    frames = compute_kinematics(q)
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


def inertia_derivatives(q, m_load, h=1e-6):
    dB = np.zeros((7, 7, 7))  # [k, i, j] = dB_ij / dq_k
    for k in range(7):
        dq = np.zeros(7)
        dq[k] = h
        dB[k] = (compute_inertia_matrix(q + dq, m_load) - compute_inertia_matrix(q - dq, m_load)) / (2 * h)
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


def clik_step(q, q_ref, v_cart, k_n=0.5, k_dls=0.03, e=None, K=None):
    frames = compute_kinematics(q)
    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    cmd = v_cart if e is None else K @ e
    return J_dls @ cmd + (np.eye(7) - J_dls @ J) @ (k_n * (q_ref - q)), J, frames


# =====================================================================
# TRAIETTORIE DEI TRE TASK  (restituiscono t, q, q_dot, m_load, mu_x)
# =====================================================================
def trajectory_task1():
    # Fase 1: raggiungimento (CLIK proporzionale); Fase 2: saluto con inviluppo quintico
    q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
    q = q_R_0.copy()
    p_des, R_des = np.array([0.40, -0.20, 0.65]), np.eye(3)
    K = np.diag([15, 15, 15, 5, 5, 5])
    t_list, q_list, qd_list = [], [], []
    t_now = 0.0
    for _ in range(3000):
        frames = compute_kinematics(q)
        p_e, R_e = frames[-1][0:3, 3], frames[-1][0:3, 0:3]
        e_p = p_des - p_e
        e_o = 0.5 * sum(np.cross(R_e[:, k], R_des[:, k]) for k in range(3))
        e = np.concatenate((e_p, e_o))
        q_dot, _, _ = clik_step(q, q_R_0, None, e=e, K=K)
        t_list.append(t_now); q_list.append(q.copy()); qd_list.append(q_dot)
        q = q + q_dot * dt
        t_now += dt
        if np.linalg.norm(e_p) < 5e-3 and np.linalg.norm(e_o) < 5e-3:
            break
    n1 = len(t_list)
    q_fin = q.copy()

    f_wave, A_wave, T_ramp = 0.5, np.radians(25), 2.0
    w = 2 * np.pi * f_wave
    for t in np.linspace(dt, 6.0, int(6.0 / dt)):
        tr = min(t / T_ramp, 1.0)
        s, ds = sigma_poly(tr), d_sigma_poly(tr) / T_ramp
        q_w = q_fin.copy()
        q_w[4] += A_wave * s * np.sin(w * t)
        qd_w = np.zeros(7)
        qd_w[4] = A_wave * (ds * np.sin(w * t) + s * w * np.cos(w * t))
        t_list.append(t_now + t); q_list.append(q_w); qd_list.append(qd_w)
    n = len(t_list)
    return (np.array(t_list), np.array(q_list), np.array(qd_list),
            np.full(n, m_g), np.zeros(n), {'n_phase1': n1})


def trajectory_task2():
    q = np.radians([-102.47, -158.37, -135.46, -105.46, -121.16, -67.64, -147.09])
    q_0 = q.copy()
    t_arr = np.arange(0, 3.0, dt)
    q_list, qd_list = [], []
    for t in t_arr:
        v = np.zeros(6)
        if t <= 1.0:
            tn = t / 1.0
            v[2] = 0.55 * (30 * tn ** 2 - 60 * tn ** 3 + 30 * tn ** 4)
        else:
            vs = 0.10 * 2 * np.pi * 2 * np.cos(2 * np.pi * 2 * (t - 1.0))
            v[0], v[2] = vs * np.cos(np.radians(45)), vs * np.sin(np.radians(45))
        q_dot, _, _ = clik_step(q, q_0, v)
        q_list.append(q.copy()); qd_list.append(q_dot)
        q = q + q_dot * dt
    n = len(t_arr)
    return t_arr, np.array(q_list), np.array(qd_list), np.full(n, m_g + 0.30), np.zeros(n), {}


def trajectory_task3():
    q_R_current = np.array([-2.425637, -1.419111, -3.138401, -1.275871, -2.281310, -1.479190, -1.679364])
    q, q_0 = q_R_current.copy(), q_R_current.copy()
    p_M0, p_pour = np.array([0.30, 0.0, 0.65]), np.array([0.40, -0.20, 0.18])
    d_M_S, theta_max = np.array([0, 0, 0.10]), np.radians(100)
    t_arr = np.arange(0, 9.5 + dt, dt)
    q_list, qd_list, m_list, mu_list = [], [], [], []
    for t in t_arr:
        if t <= 2.0:
            tau = t / 2.0
            v_M = (d_sigma_poly(tau) / 2.0) * (p_pour - p_M0)
            theta, theta_dot, m_s = 0.0, 0.0, m_sh_full
        elif t <= 5.0:
            tau = (t - 2.0) / 3.0
            v_M = np.zeros(3)
            theta, theta_dot, m_s = theta_max * sigma_poly(tau), (theta_max / 3.0) * d_sigma_poly(tau), m_sh_full
        elif t <= 6.5:
            tau = (t - 5.0) / 1.5
            v_M = np.zeros(3)
            theta, theta_dot, m_s = theta_max, 0.0, m_sh_empty + m_liq * (1 - sigma_poly(tau))
        else:
            tau = (t - 6.5) / 3.0
            v_M = np.zeros(3)
            theta = theta_max * (1 - sigma_poly(tau))
            theta_dot, m_s = -(theta_max / 3.0) * d_sigma_poly(tau), m_sh_empty
        R_x = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
        omega_S = np.array([theta_dot, 0, 0])
        v_S = v_M - np.cross(omega_S, R_x @ d_M_S)
        q_dot, _, _ = clik_step(q, q_0, np.concatenate([v_S, omega_S]))
        q_list.append(q.copy()); qd_list.append(q_dot)
        m_list.append(m_g + m_s)
        mu_list.append(m_s * g_acc * (0.04 * np.cos(theta) - d_C * np.sin(theta)))
        q = q + q_dot * dt
    return t_arr, np.array(q_list), np.array(qd_list), np.array(m_list), np.array(mu_list), {}


# =====================================================================
# DINAMICA SULLA TRAIETTORIA
# =====================================================================
def run_dynamics(t, q_h, qd_h, m_h, mu_h, centered_acc=False):
    N = len(t)
    if centered_acc:
        qdd_h = np.gradient(qd_h, dt, axis=0)
    else:
        qdd_h = np.zeros_like(qd_h)
        qdd_h[1:] = (qd_h[1:] - qd_h[:-1]) / dt
    out = {k: [] for k in ('tau', 'E', 'P', 'lam', 'sym', 'skew')}
    rng = np.random.default_rng(0)
    for k in range(N):
        q, qd, qdd, m_load = q_h[k], qd_h[k], qdd_h[k], m_h[k]
        frames = compute_kinematics(q)
        B = compute_inertia_matrix(q, m_load)
        dB = inertia_derivatives(q, m_load)
        C = coriolis_matrix(dB, qd)
        g_q = gravity_torque(frames, m_load, mu_h[k])
        tau = B @ qdd + C @ qd + F_v @ qd + g_q

        B_dot = np.einsum('kij,k->ij', dB, qd)
        x = rng.standard_normal(7); x /= np.linalg.norm(x)
        out['tau'].append(tau)
        out['E'].append(0.5 * qd @ B @ qd + potential_energy(frames, m_load))
        out['P'].append(qd @ (tau - F_v @ qd))
        out['lam'].append(np.linalg.eigvalsh(0.5 * (B + B.T)).min())
        out['sym'].append(np.linalg.norm(B - B.T, np.inf))
        out['skew'].append(abs(x @ (B_dot - 2 * C) @ x))
    return {k: np.array(v) for k, v in out.items()}


print("Simulazione Task 1 ..."); tr1 = trajectory_task1(); d1_ = run_dynamics(*tr1[:5])
print("Simulazione Task 2 ..."); tr2 = trajectory_task2(); d2_ = run_dynamics(*tr2[:5])
print("Simulazione Task 3 ..."); tr3 = trajectory_task3(); d3_ = run_dynamics(*tr3[:5])

# Bilancio di potenza sul Task 2 REALE (accelerazione centrata, coerente con E_dot)
d2c = run_dynamics(*tr2[:5], centered_acc=True)
t2 = tr2[0]
r_t = np.gradient(d2c['E'], dt) - d2c['P']
mask = np.ones_like(r_t, dtype=bool)
mask[[0, -1]] = False                      # estremi di np.gradient: 1° ordine
k_step = int(round(1.0 / dt))              # inizio shaking: salto di velocità
mask[max(k_step - 2, 0):k_step + 3] = False
r_max = np.max(np.abs(r_t[mask]))
r_max_all = np.max(np.abs(r_t[1:-1]))

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t2, r_t, 'k-', linewidth=1.5, label='Residuo $r(t)$')
ax.axvline(1.0, color='gray', linestyle=':')

lim = max(3.5, 1.2 * r_max)
ax.set_ylim(-lim, lim)

ax.set_title("Residuo del bilancio di potenza (Task 2)", fontsize=11, fontweight='bold')
ax.set_xlabel("Tempo [s]"); ax.set_ylabel("Potenza [W]")
ax.grid(True, linestyle='--', alpha=0.6); ax.legend()
plt.tight_layout()
plt.savefig("dinamica_bilancio.png", dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# VERIFICHE E COPPIE MASSIME
# =====================================================================
all_runs = (d1_, d2_, d3_)
lam_min = min(r['lam'].min() for r in all_runs)
sym_err = max(r['sym'].max() for r in all_runs)
skew_err = max(r['skew'].max() for r in all_runs)

tau1, tau2, tau3 = d1_['tau'], d2_['tau'], d3_['tau']
t1 = tr1[0]
sel1 = (t1 >= T_SKIP_T1) if EXCLUDE_TRANSIENTS else np.ones_like(t1, dtype=bool)
sel2 = np.ones_like(t2, dtype=bool)
if EXCLUDE_TRANSIENTS:
    sel2 = np.abs(t2 - 1.0) > T_SKIP_T2

tau_max_t1 = np.abs(tau1[sel1]).max(axis=0)
tau_max_t2 = np.abs(tau2[sel2]).max(axis=0)
tau_max_t3 = np.abs(tau3).max(axis=0)

np.set_printoptions(precision=2, suppress=True, linewidth=160)
print("\n--- DIAGNOSTICA (coppie massime per giunto [Nm]) ---")
print("Task 1 completo        :", np.abs(tau1).max(axis=0))
print(f"Task 1 (t >= {T_SKIP_T1} s)   :", np.abs(tau1[t1 >= T_SKIP_T1]).max(axis=0))
n1 = tr1[5]['n_phase1']
print("Task 1 solo saluto     :", np.abs(tau1[n1:]).max(axis=0))
print("Task 2 completo        :", np.abs(tau2).max(axis=0))
print(f"Task 2 (|t-1| > {T_SKIP_T2} s) :", np.abs(tau2[np.abs(t2 - 1.0) > T_SKIP_T2]).max(axis=0))
print("Task 3 completo        :", np.abs(tau3).max(axis=0))
print(f"\nlambda_min(B) = {lam_min:.3e} | max|B-B^T| = {sym_err:.2e} | "
      f"max|x^T(Bdot-2C)x| = {skew_err:.2e}")
print(f"max|r(t)| Task 2 = {r_max:.2e} W (escluso salto a t=1 s); incluso il salto: {r_max_all:.2e} W")

# =====================================================================
# LATEX
# =====================================================================
print("\n" + "=" * 50)
print("CODICE LATEX PER LE TABELLE (Copia e Incolla)")
print("=" * 50 + "\n")
print(r"\begin{table}[H]")
print(r"\centering")
print(r"\caption{Verifiche numeriche sul modello dinamico.}")
print(r"\label{tab:verifica_dinamica}")
print(r"\begin{tabular}{lcc}")
print(r"\toprule")
print(r"Verifica & Task & Esito \\")
print(r"\midrule")
print(f"$\\lambda_{{min}}(B) > 0$ & 1, 2, 3 & ${lam_min:.2e}$ \\\\")
print(f"$\\max |B - B\\transp|$ & 1, 2, 3 & ${sym_err:.2e}$ \\\\")
print(f"$\\max |x\\transp(\\dot B - 2C)x|$ & 1, 2, 3 & ${skew_err:.2e}$ \\\\")
print(f"$\\max |r(t)|$ & 2 & ${r_max:.2e}$ W \\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")
print("\n")

note = []
if EXCLUDE_TRANSIENTS:
    note.append(f"Task 1: esclusi i primi {str(T_SKIP_T1).replace('.', '{,}')} s")
    note.append(f"Task 2: esclusa la finestra $|t-1|<{str(T_SKIP_T2).replace('.', '{,}')}$ s attorno all'inizio dello shaking")
note_txt = (" (" + "; ".join(note) + ", dove la discontinuità di velocità produce un picco numerico di accelerazione)"
            ) if note else ""
print(r"\begin{table}[H]")
print(r"\centering")
print(r"\caption{Coppie massime in modulo $|\tau_{j}|_{max}$ [N\,m] richieste nei tre task (braccio destro)"
      + note_txt + ".}")
print(r"\label{tab:coppie_max}")
print(r"\begin{tabular}{cccc}")
print(r"\toprule")
print(r"Giunto $j$ & Task 1 & Task 2 & Task 3 \\")
print(r"\midrule")
for j in range(7):
    print(f"{j + 1} & {tau_max_t1[j]:.2f} & {tau_max_t2[j]:.2f} & {tau_max_t3[j]:.2f} \\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")