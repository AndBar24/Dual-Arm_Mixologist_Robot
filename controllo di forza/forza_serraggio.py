import numpy as np
import matplotlib.pyplot as plt
from forza_common import simulate, F_D, F_MIN

r_p = simulate('pi', K_FI=0.0, motion=False, T_hold=1.0)      # solo proporzionale
r_pi = simulate('pi', motion=False, T_hold=1.0)               # PI

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(r_pi['t'], r_pi['f_ref'], 'k--', label='$f_d(t)$ (rampa quintica)')
ax.plot(r_p['t'], r_p['f'], color='tab:red', label='solo proporzionale')
ax.plot(r_pi['t'], r_pi['f'], color='tab:blue', label='PI')
ax.axhline(F_MIN, color='gray', linestyle=':', label='$f_{min}$')
ax.set_xlabel('t [s]'); ax.set_ylabel('$f_n$ [N]')
ax.grid(True, alpha=0.4); ax.legend()
plt.tight_layout()
plt.savefig('forza_serraggio.png', dpi=300, bbox_inches='tight')

print(f"Errore statico finale (P):  {F_D - r_p['f'][-1]:.2f} N")
print(f"Errore statico finale (PI): {F_D - r_pi['f'][-1]:.2f} N")
plt.show()