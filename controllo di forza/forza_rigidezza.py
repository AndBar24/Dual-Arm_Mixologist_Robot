import numpy as np
import matplotlib.pyplot as plt

# f_d = 1.5 f_min con f_min = 14.26 N (m_S = 0.6 kg, A_s = 0.10 m): stesso valore delle altre simulazioni di forza
k_c, f_d, M_d = 1e4, 21.4, 1.0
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
Ks = np.array([500, 1e3, 2e3, 5e3, 1e4, 3e4, 1e5])

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

err_max = 0.0
for eps, col in [(-1e-3, 'tab:blue'), (0.0, 'black'), (1e-3, 'tab:red')]:
    f_an = np.maximum(k_eq * (Delta + eps / 2), 0)
    ax[0].semilogx(K, f_an, color=col, label=rf'$\varepsilon={round(eps*1e3):+d}$ mm'.replace('+0', '0'))
    f_sim = np.array([steady_force(k, eps) for k in Ks])
    ax[0].semilogx(Ks, f_sim, 'o', color=col, markersize=4)
    kq = Ks * k_c / (Ks + k_c)
    err_max = max(err_max, np.abs(f_sim - np.maximum(kq * (Delta + eps / 2), 0)).max())
ax[0].axhline(f_d, color='gray', linestyle='--', linewidth=0.8)
ax[0].set_xlabel('Rigidezza attiva $K$ [N/m]')
ax[0].set_ylabel('Forza di serraggio $f_n$ [N]')
ax[0].set_title('Forza a regime (penetrazione $\\Delta$ fissata)')
ax[0].grid(True, alpha=0.4); ax[0].legend()

ax[1].semilogx(K, k_eq / 2 * 1e-3, 'k', label='analitica')
sens = [(steady_force(k, 1e-3) - steady_force(k, 0.0)) / 1.0 for k in Ks]   # N per mm
ax[1].semilogx(Ks, sens, 'o', color='tab:red', markersize=4, label='simulata')
ax[1].axhline(k_c / 2 * 1e-3, color='gray', linestyle='--', linewidth=0.8, label='braccio rigido')
ax[1].set_xlabel('Rigidezza attiva $K$ [N/m]')
ax[1].set_ylabel('Sensibilità $\\delta f_n/\\varepsilon$ [N/mm]')
ax[1].set_title('Sensibilità alla tolleranza')
ax[1].grid(True, alpha=0.4); ax[1].legend()

plt.tight_layout()
plt.savefig('forza_rigidezza.png', dpi=300, bbox_inches='tight')
print(f"f_d = {f_d} N | k_eq nominale = {k_eq_nom:.1f} N/m, Delta = {Delta*1e3:.2f} mm, "
      f"sensibilita' = {k_eq_nom/2*1e-3:.3f} N/mm ({100*k_eq_nom/2*1e-3/f_d:.1f}% di f_d per mm)")
print(f"braccio rigido: {k_c/2*1e-3:.1f} N/mm = {100*k_c/2*1e-3/f_d:.0f}% di f_d per mm")
print(f"errore massimo simulazione/analitica sulla forza a regime: {err_max:.3f} N")
print("sensibilita' simulata [N/mm]:", dict(zip(Ks.astype(int), np.round(sens, 3))))
plt.show()