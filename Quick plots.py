import numpy as np
import matplotlib.pyplot as plt

hours = np.arange(24)

# Model C: dual prices from Question 1
lambda_C = np.array([
    1.410, 1.410, 1.410, 1.410, 1.410, 1.410,
    1.410, 1.410, 1.910, 3.410, 3.410, 5.410,
    3.410, 3.410, 2.410, 1.89525, 1.89525,
    1.625, 2.000, 2.400, 2.100, 1.925,
    1.525, 1.410
])

# Model DP0: posted prices from hourly_results.csv
x_DP0 = np.array([
    1.410, 1.410, 1.410, 1.410, 1.410, 1.410,
    1.410, 1.410, 1.910, 3.410, 3.410, 5.410,
    3.410, 3.410, 2.410, 1.910, 1.910,
    1.410, 2.116343, 2.400, 2.116343,
    1.910, 1.410, 1.410
])

fig, ax = plt.subplots(figsize=(11, 5))

ax.step(hours, lambda_C, where="mid",
        label=r"Model C: dual price $\lambda_t$",
        linewidth=2)

ax.step(hours, x_DP0, where="mid",
        label=r"Model DP0: posted price $x_t$",
        linewidth=2, linestyle="--")

ax.set_xlabel("Hour", fontsize=13)
ax.set_ylabel("Price [DKK/kWh]", fontsize=13)
ax.set_title("Centralized dual prices vs. dynamic posted prices", fontsize=15)
ax.set_xticks(hours)
ax.tick_params(axis="both", labelsize=11)
ax.grid(alpha=0.3)
ax.legend(fontsize=12)

plt.tight_layout()
plt.savefig("DP0_vs_C_prices.png", dpi=300, bbox_inches="tight")
plt.show()