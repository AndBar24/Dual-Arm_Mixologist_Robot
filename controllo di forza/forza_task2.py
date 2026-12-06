import numpy as np
import matplotlib.pyplot as plt
from forza_common import simulate, stats, F_D, F_MIN, T_lift

# Task 2 con controllo di forza (PI): A_s = 0.10 m, m_S = 0.6 kg, f_d = 1.5 f_min
T_c = 0.5
r = simulate('pi', T_c=T_c)
t0_lift, t0_shake = T_c, T_c + T_lift

fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].plot(r['t'], r['f'], color='tab:blue', label='$f_n$ (identica sulle due mani)')
ax[0].plot(r['t'], r['f_ref'], 'k--', label='$f_d$')
ax[0].axhline(F_MIN, color='gray', linestyle=':', label='$f_{min}$')
ax[0].set_ylabel('Forza [N]'); ax[0].legend(); ax[0].grid(True, alpha=0.4)

ax[1].plot(r['t'], r['M'], color='tab:green')
ax[1].axhline(1.0, color='tab:red', linestyle='--', label='$M=1$')
ax[1].set_ylabel('Margine di aderenza $M$'); ax[1].set_xlabel('t [s]')
ax[1].legend(); ax[1].grid(True, alpha=0.4)

for a in ax:
    for tv in (t0_lift, t0_shake):
        a.axvline(tv, color='gray', linewidth=0.8)
ax[0].text(0.05, F_D + 0.5, 'chiusura', fontsize=8)
ax[0].text(t0_lift + 0.05, F_D + 0.5, 'sollevamento', fontsize=8)
ax[0].text(t0_shake + 0.05, F_D + 0.5, 'shaking', fontsize=8)

plt.tight_layout()
plt.savefig('forza_task2.png', dpi=300, bbox_inches='tight')

fmin, fmax, rms, Mmin = stats(r, t0_lift)
print(f"f_min = {F_MIN:.2f} N, f_d = {F_D} N")
print(f"Sollevamento+shaking: f_min={fmin:.2f} N, f_max={fmax:.2f} N, "
      f"errore efficace={rms:.2f} N, min M={Mmin:.2f}")
for name, a, b in [('sollevamento', t0_lift, t0_shake), ('shaking', t0_shake, r['t'][-1] + 1)]:
    m = (r['t'] >= a) & (r['t'] < b)
    print(f"{name}: f in [{r['f'][m].min():.2f}, {r['f'][m].max():.2f}] N, min M={r['M'][m].min():.2f}")
plt.show()