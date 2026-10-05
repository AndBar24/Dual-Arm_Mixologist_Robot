import numpy as np
import matplotlib.pyplot as plt

# --- 1. PARAMETRI FISICI E CINEMATICI (Braccio Destro 7-DOF) ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
m_links = [1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5]
g0 = np.array([0, 0, -9.81])
Fv = np.diag([0.05] * 7)  # Attrito viscoso

# Guadagni specifici per ogni controllore
kp_dec, kd_dec = 100.0, 20.0
kp_pdg, kd_pdg = 100.0, 20.0  # Guadagni moderati per il PD + gravità
kp_ctc, kd_ctc = 400.0, 40.0  # Guadagni alti specifici per il CTC


dt = 0.005
time = np.arange(0, 7.6 + dt, dt)
idx_transition = int(1.6 / dt)

# Configurazioni
q_init = np.array([np.pi / 2, -np.pi / 4, 0, -np.pi / 2, 0, -np.pi / 4, 0])
q_saluto = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])


# --- 2. FUNZIONI DI CINEMATICA E DINAMICA ---
def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


def compute_kinematics(q):
    dh_table = [
        [0, -np.pi / 2, d1, q[0]], [0, np.pi / 2, 0, q[1]],
        [0, -np.pi / 2, d3, q[2]], [0, np.pi / 2, 0, q[3]],
        [0, -np.pi / 2, d5, q[4]], [0, np.pi / 2, 0, q[5]],
        [0, 0, d7, q[6]]
    ]
    T_curr = np.eye(4)
    frames = [T_curr]
    for row in dh_table:
        T_curr = T_curr @ dh_matrix(*row)
        frames.append(T_curr)
    return frames


def get_B_g(q):
    """Calcola matrice di inerzia B(q) e vettore gravità g(q) per i 7 DOF"""
    frames = compute_kinematics(q)
    B = np.zeros((7, 7))
    g_vec = np.zeros(7)

    for i in range(7):
        p_prev = frames[i][0:3, 3]
        p_curr = frames[i + 1][0:3, 3]
        p_li = (p_prev + p_curr) / 2.0  # Baricentro a metà link

        J_P = np.zeros((3, 7))
        for j in range(i + 1):
            z_j = frames[j][0:3, 2]
            p_j = frames[j][0:3, 3]
            J_P[:, j] = np.cross(z_j, p_li - p_j)

        B += m_links[i] * (J_P.T @ J_P)  # Componente traslazionale
        g_vec -= m_links[i] * (J_P.T @ g0)

    # Aggiunta inerzia rotazionale fittizia per evitare singolarità matriciali
    B += np.diag([0.5, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    return B, g_vec


# Generazione polinomi quinto grado
def poly5(t, T):
    tau = t / T
    if tau > 1.0: tau = 1.0
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
    dds = (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / T ** 2
    return s, ds, dds


# --- 3. GENERAZIONE RIFERIMENTO (q_d, qd_dot, qd_ddot) ---
q_d = np.zeros((len(time), 7))
qd_dot = np.zeros((len(time), 7))
qd_ddot = np.zeros((len(time), 7))

for i, t in enumerate(time):
    if t <= 1.6:
        # Fase 1: Raggiungimento (Polinomio di raccordatura perfetto)
        s, ds, dds = poly5(t, 1.6)
        q_d[i] = q_init + s * (q_saluto - q_init)
        qd_dot[i] = ds * (q_saluto - q_init)
        qd_ddot[i] = dds * (q_saluto - q_init)
    else:
        # Fase 2: Saluto (Oscillazione su q5)
        q_d[i] = q_saluto.copy()
        A = np.radians(25)
        f = 0.5
        q_d[i, 4] = q_saluto[4] + A * np.sin(2 * np.pi * f * (t - 1.6))
        qd_dot[i, 4] = A * 2 * np.pi * f * np.cos(2 * np.pi * f * (t - 1.6))
        qd_ddot[i, 4] = -A * (2 * np.pi * f) ** 2 * np.sin(2 * np.pi * f * (t - 1.6))

# --- 4. SIMULAZIONE DEI 3 CONTROLLORI ---
controllers = ['PD_dec', 'PD_g', 'CTC']
results = {}

for ctrl in controllers:
    print(f"Simulazione controllore: {ctrl}...")
    q = q_init.copy()
    q_dot = np.zeros(7)

    q_hist, err_hist, tau_hist, ep_hist = [], [], [], []

    for i, t in enumerate(time):
        B, g_vec = get_B_g(q)

        e = q_d[i] - q
        e_dot = qd_dot[i] - q_dot

        # Leggi di controllo
        if ctrl == 'PD_dec':
            tau = kp_dec * e + kd_dec * e_dot
        elif ctrl == 'PD_g':
            tau = kp_pdg * e + kd_pdg * e_dot + g_vec
        elif ctrl == 'CTC':
            tau = B @ (qd_ddot[i] + kd_ctc * e_dot + kp_ctc * e) + g_vec + Fv @ q_dot

        # Dinamica del plant (Eulero semi-implicito)
        q_ddot = np.linalg.solve(B, tau - g_vec - Fv @ q_dot)
        q_dot = q_dot + q_ddot * dt
        q = q + q_dot * dt

        # Salvataggio dati
        q_hist.append(q.copy())
        err_hist.append(e.copy())
        tau_hist.append(tau.copy())

        # Errore cartesiano (Norma della differenza tra posizioni end-effector)
        pe_d = compute_kinematics(q_d[i])[-1][0:3, 3]
        pe_real = compute_kinematics(q)[-1][0:3, 3]
        ep_hist.append(np.linalg.norm(pe_d - pe_real))

    results[ctrl] = {
        'q': np.array(q_hist),
        'err': np.array(err_hist),
        'tau': np.array(tau_hist),
        'ep': np.array(ep_hist)
    }

# --- 5. STAMPA METRICHE PER LA TESI ---
print("\n=== VALORI DA INSERIRE NELLA TABELLA 1.2 E TESTO ===")
for ctrl in controllers:
    err = results[ctrl]['err']
    norm_e = np.linalg.norm(err, axis=1)
    max_e = np.max(norm_e)
    rms_e = np.sqrt(np.mean(norm_e ** 2))
    max_ep = np.max(results[ctrl]['ep'])
    print(f"[{ctrl}] max||e||: {max_e:.4f} rad | RMS||e||: {rms_e:.4f} rad | max||ep||: {max_ep:.4f} m")

# Verifica picco di errore CTC all'innesco del saluto (t=1.6)
err_ctc_q5 = results['CTC']['err'][:, 4]
picco_saluto = np.max(np.abs(err_ctc_q5[idx_transition:idx_transition + int(0.5 / dt)]))
print(f"\n[CTC] Picco di errore localizzato all'innesco del saluto (q_5): {picco_saluto:.4f} rad")

# --- 6. GRAFICI ---
colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

# FIGURA 1: Dettagli CTC (controllo_task1.png)
fig1, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

# (a) Traiettorie (mostriamo q_d tratteggiato e q continuo)
for i in range(7):
    axs[0].plot(time, q_d[:, i], color=colors[i], linestyle='--', alpha=0.5)
    axs[0].plot(time, results['CTC']['q'][:, i], color=colors[i], label=labels[i])
axs[0].set_ylabel("Posizione [rad]")
axs[0].set_title("(a) Traiettorie desiderate (tratteggiate) e reali (continue)")
axs[0].legend(loc='upper right', ncol=7, fontsize=8)

# (b) Errori
for i in range(7):
    axs[1].plot(time, results['CTC']['err'][:, i], color=colors[i])
axs[1].set_ylabel("Errore $e$ [rad]")
axs[1].set_title("(b) Errori di giunto")

# (c) Coppie
for i in range(7):
    axs[2].plot(time, results['CTC']['tau'][:, i], color=colors[i])
axs[2].set_ylabel(r"Coppia $\tau$ [Nm]")
axs[2].set_xlabel("Tempo [s]")
axs[2].set_title("(c) Coppie comandate")

for ax in axs:
    ax.axvline(1.6, color='k', linestyle=':', alpha=0.5)
    ax.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("controllo_task1.png", dpi=300, bbox_inches='tight')

# FIGURA 2: Confronto Logaritmico (controllo_task1_confronto.png)
fig2, ax_comp = plt.subplots(figsize=(10, 5))

ax_comp.plot(time, np.linalg.norm(results['PD_dec']['err'], axis=1), 'r-', linewidth=2, label='PD decentralizzato')
ax_comp.plot(time, np.linalg.norm(results['PD_g']['err'], axis=1), 'b--', linewidth=2, label='PD + gravità')
ax_comp.plot(time, np.linalg.norm(results['CTC']['err'], axis=1), 'g-', linewidth=2, label='CTC')

ax_comp.set_yscale('log')
ax_comp.axvline(1.6, color='k', linestyle=':', alpha=0.5, label='Inizio saluto')
ax_comp.set_ylabel(r"Norma dell'errore $\|e(t)\|$ [rad]")
ax_comp.set_xlabel("Tempo [s]")
ax_comp.set_title("Confronto della norma dell'errore di giunto (scala logaritmica)")
ax_comp.grid(True, which="both", linestyle='--', alpha=0.6)
ax_comp.legend()

plt.tight_layout()
plt.savefig("controllo_task1_confronto.png", dpi=300, bbox_inches='tight')

plt.show()
