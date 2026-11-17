
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Project directories
project_root = Path(__file__).resolve().parents[1]
results_dir = project_root / "results"

# Load benchmark data
data = np.genfromtxt(
    results_dir / "benchmark_sparse.csv",
    delimiter=",",
    names=True,
)

N = data["N"]
dense = data["dense_us"]
sparse = data["sparse_us"]

# Fit the scaling for larger systems
mask = N >= 50

p_dense, log_a_dense = np.polyfit(
    np.log(N[mask]),
    np.log(dense[mask]),
    1,
)

p_sparse, log_a_sparse = np.polyfit(
    np.log(N[mask]),
    np.log(sparse[mask]),
    1,
)

print(f"Dense scaling exponent:  {p_dense:.2f}")
print(f"Sparse scaling exponent: {p_sparse:.2f}")

# Plot
fig, ax = plt.subplots(figsize=(6, 4))

ax.loglog(N, dense, "o-", label="Dense RK4")
ax.loglog(N, sparse, "s-", label="Sparse RK4")

ax.loglog(
    N,
    np.exp(log_a_dense) * N**p_dense,
    "--",
    label=fr"Dense fit: $N^{{{p_dense:.2f}}}$",
)

ax.loglog(
    N,
    np.exp(log_a_sparse) * N**p_sparse,
    "--",
    label=fr"Sparse fit: $N^{{{p_sparse:.2f}}}$",
)

ax.set_xlabel("Number of states N")
ax.set_ylabel("Time per RK4 step (µs)")
ax.legend()
ax.grid(True, which="both", alpha=0.2)

fig.tight_layout()
fig.savefig(
    results_dir / "benchmark_dense_sparse.png",
    dpi=300,
)

plt.close(fig)
