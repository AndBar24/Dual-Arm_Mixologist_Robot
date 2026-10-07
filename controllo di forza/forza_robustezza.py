import numpy as np
import matplotlib.pyplot as plt
from forza_common import simulate, F_D, k_c, K_CED

k_eq = K_CED * k_c / (K_CED + k_c)
eps_list = np.linspace(-2e-3, 2e-3, 9)


def f_regime(scheme, eps):
    r = simulate(scheme, eps=eps, motion=False, T_hold=2.5)
    m = r['t'] >= r['t'][-1] - 0.2
    return r['f'][m].mean()


f_ced = np.array([f_regime('cedevolezza', e) for e in eps_list])
f_pi = np.array([f_regime('pi', e) for e in eps_list])
f_cin = np.maximum(k_c / 2 * eps_list, 0.0)             # presa cinematica (analitica)
f_prev = np.maximum(F_D + k_eq * eps_list / 2, 0.0)     # previsione cedevolezza

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(eps_list * 1e3, f_cin, color='tab:red', label='presa cinematica')
ax.plot(eps_list * 1e3, f_prev, color='tab:orange', label='cedevolezza (previsione)')
ax.plot(eps_list * 1e3, f_ced, 'o', color='tab:orange', label='cedevolezza (sim.)')
ax.plot(eps_list * 1e3, f_pi, 's-', color='tab:blue', label='PI (sim.)')
ax.axhline(F_D, color='k', linestyle='--', linewidth=0.8, label='$f_d$')
ax.set_xlabel('$\\varepsilon$ [mm]'); ax.set_ylabel('$f_n$ a regime [N]')
ax.grid(True, alpha=0.4); ax.legend()
plt.tight_layout()
plt.savefig('forza_robustezza.png', dpi=300, bbox_inches='tight')

print("Righe per tab:robustezza_forza")
for e in (-1e-3, 0.0, 1e-3):
    i = int(np.argmin(abs(eps_list - e)))
    print(f"${e*1e3:+.0f}$ & {f_prev[i]:.2f} & {f_ced[i]:.2f} & {f_pi[i]:.2f} \\\\")
plt.show()