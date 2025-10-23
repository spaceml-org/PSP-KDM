from __future__ import annotations

import matplotlib.pyplot as plt


def plot_cdf(x_grid, cdf_vals, run_prefix, parameter, display_name):
    # Plot CDF
    fig = plt.figure(figsize=(5, 3))
    plt.plot(x_grid, cdf_vals, label="CDF")
    plt.title(f"CDF for {display_name}")
    plt.xlabel(parameter)
    plt.ylabel("P(X ≤ x)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"runs/{run_prefix}_cdf.png")

    fig.suptitle(f"runs/{run_prefix}_cdf.png", y=1.1, va='bottom')

    return fig
