#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt

# ── user toggles ──────────────────────────────────────────────────────────────
FILES = {
  "quad_peaks_0.txt"  : 0,
  "quad_peaks_16.txt" : 16.1,
  "quad_peaks_5.txt"  : 4.7,
  "quad_peaks_3.txt"  : 2.8,
  "quad_peaks_2.txt"  : 2.2,
  "quad_peaks_60.txt"  : 60,
}

MOIRE_LENGTH = {
  0    : 0.325,
  16.1 : 1.15,
  4.7  : 3.49,
  2.8  : 4.89,
  2.2  : 5.59,
  60    : 0.325,
}

Y_OFFSETS = {
  0    : 0.00,
  16.1 : 0.002,
  4.7  : 0.004,
  2.8  : 0.0055,
  2.2  : -0.002,
  60    : -0.004,
}

SIZE_MIN = 0.01
SIZE_MAX = 100
COLORS = ["#00a3a3", 
           "#0080cc", "#0066cc", "#004c99",
           "#003366", "#cc3300"]
fs = 14

# ── helpers ───────────────────────────────────────────────────────────────────

def normalise(arr):
  mx = np.nanmax(arr)
  return arr / mx if mx and not np.isnan(mx) else arr

def to_size(act):
  return SIZE_MIN + (SIZE_MAX - SIZE_MIN) * act

# ── plot ──────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(4, 4))

for i, (fpath, angle) in enumerate(FILES.items()):
  data  = np.loadtxt(fpath, comments="#")
  color = COLORS[i % len(COLORS)]
  lm    = MOIRE_LENGTH[angle]
  y_off = Y_OFFSETS.get(angle, 0.0)
  label = f"${angle}^{{\\circ}}$ ({lm:.1f} nm)"

  field      = data[:, 0] * 1e4
  peak_lower = data[:, 1] + y_off
  act_lower  = normalise(data[:, 3])
  peak_upper = data[:, 4] + y_off
  act_upper  = normalise(data[:, 5])

  # lower branch
  mask_l = ~np.isnan(act_lower) & ~np.isnan(peak_lower)
  ax.plot(field[mask_l], peak_lower[mask_l], color=color, lw=1, alpha=0.5)
  ax.scatter(field[mask_l], peak_lower[mask_l],
             s=to_size(act_lower[mask_l]), color=color,
             linewidths=0, label=label, marker="h")

  # upper branch — same color, no duplicate label
  mask_u = ~np.isnan(act_upper) & ~np.isnan(peak_upper)
  ax.plot(field[mask_u], peak_upper[mask_u], color=color, lw=1, alpha=0.5)
  ax.scatter(field[mask_u], peak_upper[mask_u],
             s=to_size(act_upper[mask_u]), color=color, linewidths=0,
             marker="h")

ax.set_xlabel("Electric field (mV/nm)", fontsize=fs)
# ax.set_ylabel("Energy (eV)")
ax.set_yticks([])
ax.axvline(0, color="gray", lw=0.8, ls=":")
# ax.legend(frameon=False, loc=1)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xticks([-20, -10,  0, 10, 20])
ax.set_xticklabels([ '-20', '-10', '0', '10', '20'], fontsize=fs)

plt.tight_layout()
plt.savefig("peaks_activity.png", dpi=300, bbox_inches="tight", pad_inches=0.02,
            transparent=True)
plt.show()
