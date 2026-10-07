import numpy as np
import matplotlib.pyplot as plt
from forza_common import simulate, stats, F_D, F_MIN, T_lift

T_c = 0.5
schemi = [('cinematico', 'Presa cinematica', 'tab:red'),
          ('cedevolezza', 'Cedevolezza attiva', 'tab:orange'),
          ('pi', 'Ibrido con PI', 'tab:blue')]

fig, ax = plt.subplots(figsize=(10, 4.8))
print("Righe per tab:confronto_forza")
for key, nome, col in schemi:
    r = simulate(key, T_c=T_c)
    ax.plot(r['t'], r['f'], color=col, label=nome)
    fmin, fmax, rms, Mmin = stats(r, T_c)
    print(f"{nome} & {fmin:.2f} & {fmax:.2f} & {rms:.2f} & {Mmin:.2f} \\\\")

ax.axhline(F_D, color='k', linestyle='--', linewidth=0.8, label='$f_d$')
ax.axhline(F_MIN, color='gray', linestyle=':', label='$f_{min}$')
for tv in (T_c, T_c + T_lift):
    ax.axvline(tv, color='gray', linewidth=0.8)
ax.set_xlabel('t [s]'); ax.set_ylabel('$f_n$ [N]')
ax.grid(True, alpha=0.4); ax.legend(ncol=2)
plt.tight_layout()
plt.savefig('forza_confronto.png', dpi=300, bbox_inches='tight')
plt.show()