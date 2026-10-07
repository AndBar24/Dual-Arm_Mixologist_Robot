import numpy as np
import matplotlib.pyplot as plt

k_c, f_d, M_d = 1e4, 10.0, 1.0
K_nom = 2e3
k_eq_nom = K_nom * k_c / (K_nom + k_c)
Delta = f_d / k_eq_nom                      # penetrazione comandata (progettata per K = 2e3)


def steady_force(K, eps, T=4.0, dt=1e-3):
    """Impedenza 1D in contatto con parete a distanza -eps/2 (eps>0: parete piu' vicina)."""
    K_D = 2 * np.sqrt(M_d * K)
    z = zd = 0.0
    xi_w = -eps / 2
    for _ in range(int(T / dt)):
        f = k_c * max((Delta - z) - xi_w, 0.0)
        zdd = (f - K_D * zd - K * z) / M_d
        zd += zdd * dt
        z += zd * dt
    return k_c * max((Delta - z) - xi_w, 0.0)


K = np.logspace(2.5, 5, 300)
k_eq = K * k_c / (K + k_c)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

for eps, col in [(-1e-3, 'tab:blue'), (0.0, 'black'), (1e-3, 'tab:red')]:
    f_an = np.maximum(k_eq * (Delta + eps / 2), 0)
    ax[0].semilogx(K, f_an, color=col, label=rf'$\varepsilon={eps*1e3:+.0f}$ mm')
    Ks = np.array([500, 1e3, 2e3, 5e3, 1e4, 3e4, 1e5])
    ax[0].semilogx(Ks, [steady_force(k, eps) for k in Ks], 'o', color=col, markersize=4)
ax[0].axhline(f_d, color='gray', linestyle='--', linewidth=0.8)
ax[0].set_xlabel('Rigidezza attiva $K$ [N/m]')
ax[0].set_ylabel('Forza di serraggio $f_n$ [N]')
ax[0].set_title('Forza a regime (penetrazione $\\Delta$ fissata)')
ax[0].grid(True, alpha=0.4); ax[0].legend()

ax[1].semilogx(K, k_eq / 2 * 1e-3, 'k', label='analitica')
Ks = np.array([500, 1e3, 2e3, 5e3, 1e4, 3e4, 1e5])
sens = [(steady_force(k, 1e-3) - steady_force(k, 0.0)) / 1.0 for k in Ks]   # N per mm
ax[1].semilogx(Ks, sens, 'o', color='tab:red', markersize=4, label='simulata')
ax[1].axhline(k_c / 2 * 1e-3, color='gray', linestyle='--', linewidth=0.8, label='braccio rigido')
ax[1].set_xlabel('Rigidezza attiva $K$ [N/m]')
ax[1].set_ylabel('Sensibilit\\`a $\\delta f_n/\\varepsilon$ [N/mm]')
ax[1].set_title('Sensibilit\\`a alla tolleranza')
ax[1].grid(True, alpha=0.4); ax[1].legend()

plt.tight_layout()
plt.savefig('forza_rigidezza.png', dpi=300, bbox_inches='tight')
print(f"k_eq nominale = {k_eq_nom:.1f} N/m, Delta = {Delta*1e3:.2f} mm, "
      f"sensibilita' = {k_eq_nom/2*1e-3:.2f} N/mm")
plt.show()