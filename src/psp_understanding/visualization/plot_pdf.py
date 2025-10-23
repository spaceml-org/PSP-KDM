from __future__ import annotations

import matplotlib.pyplot as plt


def plot_pdf(x_grid, cdf_vals, run_prefix, parameter, file_name):
    # Plot CDF
    fig = plt.figure(figsize=(5, 3))
    plt.plot(x_grid, cdf_vals, label="PDF")
    plt.title(f"PDF for {file_name}")
    plt.xlabel(parameter)
    plt.ylabel("P(X = x)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"runs/{run_prefix}_pdf.png")

    fig.suptitle(f"runs/{run_prefix}_pdf.png", y=1.1, va='bottom')
    return fig
