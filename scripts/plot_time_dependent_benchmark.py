
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
results_dir = project_root / "results"

data = np.genfromtxt(
    results_dir / "benchmark_time_dependent_sparse.csv",
    delimiter=",",
    names=True,
)

N = data["N"]
rebuild = data["rebuild_us"]
split = data["split_us"]

# Fit power laws
p_rebuild, log_a_rebuild = np.polyfit(
    np.log(N), np.log(rebuild), 1
)

p_split, log_a_split = np.polyfit(
    np.log(N), np.log(split), 1
)

print(f"Rebuild exponent: {p_rebuild:.2f}")
print(f"Split exponent:   {p_split:.2f}")

# Plot
fig, ax = plt.subplots(figsize=(6, 4))

ax.loglog(N, rebuild, "o-", label="Rebuild sparse H(t)")
ax.loglog(N, split, "s-", label="Split H0 + Ω(t)V")

ax.loglog(
    N,
    np.exp(log_a_rebuild) * N**p_rebuild,
    "--",
    label=fr"Rebuild fit: $N^{{{p_rebuild:.2f}}}$",
)

ax.loglog(
    N,
    np.exp(log_a_split) * N**p_split,
    "--",
    label=fr"Split fit: $N^{{{p_split:.2f}}}$",
)

ax.set_xlabel("Number of states N")
ax.set_ylabel("Time per RK4 step (µs)")
ax.legend()
ax.grid(True, which="both", alpha=0.2)

fig.tight_layout()

fig.savefig(
    results_dir / "benchmark_time_dependent_sparse.png",
    dpi=300,
)

plt.close(fig)
