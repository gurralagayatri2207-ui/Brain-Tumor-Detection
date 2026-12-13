import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt




def plot_history(histories, path):
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history["accuracy"]; val_acc += h.history["val_accuracy"]
        loss += h.history["loss"]; val_loss += h.history["val_loss"]
    ep = range(1, len(acc) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1); plt.plot(ep, acc, label="Training"); plt.plot(ep, val_acc, label="Validation")
    plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()
    plt.subplot(1, 2, 2); plt.plot(ep, loss, label="Training"); plt.plot(ep, val_loss, label="Validation")
    plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


