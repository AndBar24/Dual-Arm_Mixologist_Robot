import numpy as np
import matplotlib.pyplot as plt
from forza_common import simulate, stats, F_D, F_MIN, T_lift

# Confronto tra schemi sul Task 2 (chiusura + sollevamento + shaking):
# A_s = 0.10 m, m_S = 0.6 kg, f_d = 1.5 f_min (parametri centralizzati in forza_common.py)
T_c = 0.5
t0_lift, t0_shake = T_c, T_c + T_lift

schemi = [
    ('cinematico', 'Presa cinematica', 'tab:red'),
    ('cedevolezza', 'Cedevolezza attiva', 'tab:orange'),
    ('pi', 'Ibrido con PI', 'tab:blue'),
]

fig, ax = plt.subplots(figsize=(10, 4.8))
print("Righe per tab:confronto_forza (sollevamento + shaking)")

for key, nome, col in schemi:
    r = simulate(key, T_c=T_c)
    ax.plot(r['t'], r['f'], color=col, label=nome)
    fmin, fmax, rms, Mmin = stats(r, r['t_move0'])
    print(f"{nome} & {fmin:.2f} & {fmax:.2f} & {rms:.2f} & {Mmin:.2f} \\\\")

ax.axhline(F_D, color='k', linestyle='--', linewidth=0.8, label='$f_d$')
ax.axhline(F_MIN, color='gray', linestyle=':', label='$f_{min}$')

for tv in (t0_lift, t0_shake):
    ax.axvline(tv, color='gray', linewidth=0.8)

y_top = ax.get_ylim()[1]
ax.text(0.05, y_top * 0.94, 'chiusura', fontsize=8)
ax.text(t0_lift + 0.05, y_top * 0.94, 'sollevamento', fontsize=8)
ax.text(t0_shake + 0.05, y_top * 0.94, 'shaking', fontsize=8)

ax.set_xlabel('t [s]')
ax.set_ylabel('$f_n$ [N]')
ax.grid(True, alpha=0.4)
ax.legend(ncol=2)

plt.tight_layout()
plt.savefig('forza_confronto.png', dpi=300, bbox_inches='tight')
plt.show()
