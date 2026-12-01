import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

FILES = {
    "quad_peaks_0.txt": 0,
     "quad_peaks_16.txt": 16.1,
     "quad_peaks_5.txt": 4.7,
     "quad_peaks_3.txt": 2.8,
    "quad_peaks_2.txt": 2.2,
    "quad_peaks_60.txt": 60
}
MOIRE_LENGTH = {
    0: 0.325,
    16.1: 1.15,
    4.7: 3.49,
    2.8: 4.89,
    2.2: 5.59,
    60: 0.325
}
FIELD_CONV = 1e4
DERIV_CONV = 0.1
fs = 14

colors = [
    "#00a3a3",
    # "#0080cc",
    # "#0066cc",
    # "#004c99",
    "#003366",
    "#cc3300"
]

# ── experiment colors: black for BL, magenta for TL ──────────────────────────
EXP_COLORS = {
    "TL": "black",   # black — stands out from all blues/teals
}

fig, ax = plt.subplots(figsize=(5, 4))

# ── theory curves ─────────────────────────────────────────────────────────────
for (filename, angle), color in zip(FILES.items(), colors):
    try:
        data = np.loadtxt(filename)
        fields = data[:, 0] * FIELD_CONV
        quad_deriv = data[:, 2] * DERIV_CONV
        lm = MOIRE_LENGTH.get(angle, None)
        label = f"${angle}^{{\\circ}}$ ({lm:.2f} nm)" if lm else f"${angle}^{{\\circ}}$"
        ax.plot(fields, quad_deriv, 'o-', ms=3, lw=1.2, label=label, color=color)
    except Exception as e:
        print(f"Skipping {filename}: {e}")

# ── experiment from Fig. 2f ───────────────────────────────────────────────────
df = pd.read_excel("HeinzGroup.xlsx", sheet_name="Fig. 2f", header=0)
field_exp = df.iloc[:, 0].values * 1000   # V/nm → mV/nm

# Trilayer
tl_exp = df.iloc[:, 2].values
ax.plot(field_exp, tl_exp, '^-', ms=5, lw=1.2,
        color=EXP_COLORS["TL"], label="Expt.(8 nm)", zorder=5)

# ── formatting ────────────────────────────────────────────────────────────────
ax.set_ylabel(r"p ($e\cdot\mathrm{nm}$)", fontsize=fs)
ax.set_xlabel("Electric field (mV/nm)", fontsize=fs)
ax.axhline(0, color='gray', lw=1, ls=':')
ax.axhline(0.64, color='gray', lw=1, ls='--')
ax.axhline(-0.64, color='gray', lw=1, ls='--')
ax.legend(fontsize=fs-2, frameon=False, loc=3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlim(-105, 105)
ax.set_ylim(-0.8, 0.8)
ax.set_xticks([-100, -50, 0, 50, 100])
ax.set_xticklabels(['-100', '-50', '0', '50', '100'], fontsize=fs)
ax.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])
ax.set_yticklabels(['-0.6', '-0.3', '0', '0.3', '0.6'], fontsize=fs)
plt.tight_layout()
plt.savefig("combined_derivative.png", dpi=300, bbox_inches="tight", transparent=True)
plt.show()
