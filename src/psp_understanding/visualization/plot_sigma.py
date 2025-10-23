import matplotlib.pyplot as plt

def plot_sigma(sigmas, run_prefix, parameter):
    plt.figure(figsize=(5, 3))
    plt.title('Sigma')
    plt.plot(sigmas)
    plt.savefig(f"runs/{run_prefix}_{parameter}_sigmas.png")

