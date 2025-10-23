import matplotlib.pyplot as plt

def plot_losses(losses, run_prefix, parameter):
    plt.figure(figsize=(5, 3))
    plt.title('Loss')
    plt.plot(losses)
    plt.savefig(f"runs/{run_prefix}_{parameter}_loss.png")

