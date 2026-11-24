import numpy as np
import matplotlib.pyplot as plt

# Avvicinamento 1D lungo l'asse di presa (xi positivo verso lo shaker, parete in xi = 0)
k_c = 1e4
v_a, gap = 0.05, 0.03                 # velocita' di approccio e distanza iniziale
f_d, K, M_d = 21.4, 2e3, 1.0          # f_d = 1.5 f_min con f_min = 14.26 N (m_S = 0.6 kg, A_s = 0.10 m)
k_eq = K * k_c / (K + k_c)
Delta = f_d / k_eq                    # penetrazione comandata finale (stessa nei due casi)
K_D = 2 * np.sqrt(M_d * K)            # smorzamento critico
dt, T = 1e-4, 2.0
t = np.arange(0, T, dt)


def xi_ref(tt):
    return min(-gap + v_a * tt, Delta)


def xi_ref_dot(tt):
    return v_a if (-gap + v_a * tt) < Delta else 0.0


# --- caso A: anello di posizione rigido (massa efficace m_h, rigidezza K_rig: valori assunti) ---
m_h, K_rig = 1.0, 2e4
K_D_rig = 2 * 0.2 * np.sqrt(m_h * K_rig)
x, xd = -gap, v_a
fA, devA = [], []
for tt in t:
    f = k_c * max(x, 0.0)
    xdd = (K_rig * (xi_ref(tt) - x) + K_D_rig * (xi_ref_dot(tt) - xd) - f) / m_h
    xd += xdd * dt
    x += xd * dt
    fA.append(f); devA.append(xi_ref(tt) - x)

# --- caso B: controllo di impedenza (terna cedevole), anello interno ideale ---
z, zd = 0.0, 0.0
fB, zB = [], []
for tt in t:
    xi_c = xi_ref(tt) - z
    f = k_c * max(xi_c, 0.0)
    zdd = (f - K_D * zd - K * z) / M_d
    zd += zdd * dt
    z += zd * dt
    fB.append(f); zB.append(z)

fA, fB = np.array(fA), np.array(fB)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(t, fA, color='tab:red', label='anello rigido')
ax[0].plot(t, fB, color='black', label='impedenza')
ax[0].axhline(f_d, color='gray', linestyle='--', linewidth=0.8, label='$f_d$')
ax[0].set_xlabel('t [s]'); ax[0].set_ylabel('$f_n$ [N]')
ax[0].set_title('Forza di contatto'); ax[0].grid(True, alpha=0.4); ax[0].legend()

ax[1].plot(t, np.array(devA) * 1e3, color='tab:red', label='rigido: $\\xi_d-\\xi$')
ax[1].plot(t, np.array(zB) * 1e3, color='black', label='impedenza: $z$')
ax[1].set_xlabel('t [s]'); ax[1].set_ylabel('scostamento [mm]')
ax[1].set_title('Scostamento dal riferimento'); ax[1].grid(True, alpha=0.4); ax[1].legend()

plt.tight_layout()
plt.savefig('forza_avvicinamento.png', dpi=300, bbox_inches='tight')
print(f"k_eq = {k_eq:.1f} N/m, Delta = {1e3 * Delta:.2f} mm")
print(f"Rigido    : picco {fA.max():.2f} N, regime {fA[-1]:.2f} N, sovraelongazione {fA.max() - fA[-1]:.2f} N "
      f"(regime atteso K_rig*k_c/(K_rig+k_c)*Delta = {K_rig * k_c / (K_rig + k_c) * Delta:.2f} N)")
print(f"Impedenza : picco {fB.max():.2f} N, regime {fB[-1]:.2f} N, sovraelongazione {fB.max() - fB[-1]:.2f} N")
print(f"Stima analitica v_a*sqrt(M_d*k_eq) = {v_a * np.sqrt(M_d * k_eq):.2f} N")
plt.show()