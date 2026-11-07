# plots 
# - $L_\text{easy}: [-1, 2] \to \mathbb{R}, L_\text{easy}(x) = x^3 - 3x - 2$
# - and $L_\text{hard}(x)=0.3 x^6-0.9 x^5-0.9 x^4+3.35 x^3+1.85 x^2-3.8 x-2.6$ on the same domain

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

# Objective functions on [-1, 2]
def L_easy(x):
    return x**3 - 3*x - 2

def L_hard(x):
    return (0.3*x**6 - 0.9*x**5 - 0.9*x**4
            + 3.35*x**3 + 1.85*x**2 - 3.8*x - 2.6)

xmin, xmax = -1.0, 2.0
x = np.linspace(xmin, xmax, 1000)

# The easy minimum is available analytically: L_easy'(x) = 3x^2 - 3.
easy_min_x = 1.0
easy_min_y = L_easy(easy_min_x)

# Find the global minimum of L_hard numerically.
# Scan for candidate local minima, refine each with bounded minimization,
# and also compare the interval endpoints.
grid = np.linspace(xmin, xmax, 2001)
values = L_hard(grid)
candidate_indices = np.where(
    (values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:])
)[0] + 1

candidates = [(xmin, L_hard(xmin)), (xmax, L_hard(xmax))]
for i in candidate_indices:
    result = minimize_scalar(
        L_hard,
        bounds=(grid[i - 1], grid[i + 1]),
        method="bounded",
        options={"xatol": 1e-13},
    )
    candidates.append((result.x, result.fun))

hard_min_x, hard_min_y = min(candidates, key=lambda pair: pair[1])

# Plot both functions and mark their global minima.
fig, ax = plt.subplots(figsize=(4.0, 2.5), constrained_layout=True)
ax.plot(x, L_easy(x), label=r"$L_{\mathrm{easy}}(x)$", linewidth=2)
ax.plot(x, L_hard(x), label=r"$L_{\mathrm{hard}}(x)$", linewidth=2)

ax.scatter(
    [easy_min_x, hard_min_x],
    [easy_min_y, hard_min_y],
    color="red",
    s=55,
    zorder=5,
    label="Global minima",
)

ax.set_xlim(xmin, xmax)
ax.set_xlabel("$x$")
ax.set_ylabel("$L(x)$")
ax.grid(True, alpha=0.3)
ax.legend()
fig.savefig("objective_functions.pdf", bbox_inches="tight")
plt.show()

print(f"Easy global minimum: x = {easy_min_x:.10f}, L = {easy_min_y:.10f}")
print(f"Hard global minimum: x = {hard_min_x:.10f}, L = {hard_min_y:.10f}")