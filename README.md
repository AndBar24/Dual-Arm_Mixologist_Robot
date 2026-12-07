# Dual-Arm Mixologist Robot — Fondamenti di Robotica

Implementazione in **Python** della modellazione cinematica, statica, dinamica e delle leggi di controllo del moto e di forza per un **manipolatore bimanuale antropomorfo a 14 gradi di libertà** (due bracci ridondanti da 7 DoF ciascuno), sviluppata per il progetto d'esame di **Fondamenti di Robotica**[cite: 4, 8, 96].

Il progetto valida analiticamente e numericamente tre task operativi progressivi:
1. **Task 1**: Saluto con la mano destra (raggiungimento in spazio operativo con proiezione nel nullo dello Jacobiano e oscillazione sinusoidale del polso)[cite: 22, 23, 27].
2. **Task 2**: Presa bimanuale dello shaker, sollevamento con profilo polinomiale di quinto grado e shaking diagonale ad alta frequenza[cite: 22, 30, 32, 33].
3. **Task 3**: Versamento del cocktail con rotazione attorno alla bocca dello shaker e variazione continua del carico utile[cite: 35, 36, 64].

---

## Struttura del progetto

```text
Dual-Arm Mixologist Robot/
├── cinematica/                     # Cinematica diretta (convenzione DH standard) e plot 3D wireframe
├── cinematica differenziale/       # Jacobiano geometrico, inversione DLS, spazio nullo e leggi di inseguimento
├── statica e manipolabilità/       # Dualità cineto-statica, carico trasportato ed ellissoidi di manipolabilità
├── dinamica/                       # Modello Lagrangiano (B, C, g, Fv), dinamica inversa e bilancio di potenza
├── controllo del moto/             # Confronto PD decentralizzato, PD + gravità e Computed Torque Control (CTC)
├── controllo di forza/             # Cedevolezza attiva, controllo di impedenza e controllo ibrido forza/posizione (PI)
├── generate_meshes.py              # Script ausiliario per la generazione di geometrie/mesh
├── pyproject.toml                  # Configurazione del progetto e dipendenze Python
└── uv.lock                         # Lockfile dell'ambiente virtuale (gestito tramite uv)
```

---

## Prerequisiti e installazione

Il progetto è gestito tramite **[uv](https://github.com/astral-sh/uv)** (oppure con un classico ambiente virtuale Python).

### 1. Clonazione del repository

```bash
git clone [https://github.com/AndBar24/Dual-Arm_Mixologist_Robot.git](https://github.com/AndBar24/Dual-Arm_Mixologist_Robot.git)
cd Dual-Arm_Mixologist_Robot
```

### 2. Configurazione dell'ambiente (con `uv`)

```bash
uv sync
source .venv/bin/activate
```

*(In alternativa, con `pip` standard: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy matplotlib scipy`.)*

---

## Esecuzione

Attivato l'ambiente virtuale, esegui gli script contenuti nelle rispettive cartelle dei moduli per riprodurre le simulazioni numeriche e generare i grafici (traiettorie 3D, coppie ai giunti, ellissoidi di manipolabilità e confronto tra controllori):

```bash
# Esempio: verifica della cinematica diretta e plot 3D del robot
python3 cinematica/<nome_script>.py

# Esempio: simulazione del controllo del moto (CTC vs PD)
python3 "controllo del moto"/<nome_script>.py

# Esempio: simulazione del controllo ibrido forza/posizione
python3 "controllo di forza"/<nome_script>.py
```

*(Sostituisci `<nome_script>.py` con il file specifico presente all'interno di ciascuna cartella.)*

---

## Parametri principali del modello

* **Architettura**: due bracci simmetrici da 7 DoF ancorati al bancone in $p_{0,L}^b = [0, +0.45, 0.05]^T\text{ m}$ e $p_{0,R}^b = [0, -0.45, 0.05]^T\text{ m}$[cite: 8, 19, 27].
* **Lunghezze caratteristiche (DH)**: $d_1 = 0.10\text{ m}$, $d_3 = 0.35\text{ m}$, $d_5 = 0.35\text{ m}$, $d_7 = 0.15\text{ m}$ ($a_i = 0$, $d_2 = d_4 = d_6 = 0$ per intersezione degli assi di spalla, gomito e polso)[cite: 27, 60].
* **Pianificazione**: profili temporali polinomiali di quinto grado $\sigma(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ per garantire continuità fino all'accelerazione e azzerare lo strappo (*jerk*) agli estremi[cite: 15, 53, 54].
