
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Locate the project root
project_root = Path(__file__).resolve().parents[1]

results_dir = project_root / "results"

# Read benchmark results
data = np.genfromtxt(
    results_dir / "benchmark_results.csv",
    delimiter=",",
    names=True
)

N = data["N"]
time = data["time_per_step_us"]

# Fit T(N) = a * N^p
p, log_a = np.polyfit(np.log(N), np.log(time), 1)

print(f"Measured scaling exponent: p = {p:.2f}")

plt.figure(figsize=(6, 4))

plt.loglog(N, time, "o-", label="Measured")
plt.loglog(
    N,
    np.exp(log_a) * N**p,
    "--",
    label=fr"Fit: $N^{{{p:.2f}}}$"
)

plt.xlabel("Number of states N")
plt.ylabel("Time per RK4 step (µs)")
plt.legend()
plt.tight_layout()
plt.savefig(
    results_dir / "benchmark_scaling.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()