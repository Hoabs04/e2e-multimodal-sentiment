import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE


def plot_training_curves(history: dict, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Đường cong hàm mất mát (End-to-End Raw)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["val_acc2"], label="Val Acc-2", color="green", marker="o", markersize=3)
    axes[1].set_title("Độ chính xác tập Validation (Acc-2)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(sent_preds: np.ndarray, sent_targets: np.ndarray, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    non_zeros = sent_targets != 0
    if np.any(non_zeros):
        y_true = (sent_targets[non_zeros] > 0).astype(int)
        y_pred = (sent_preds[non_zeros] > 0).astype(int)
    else:
        y_true = (sent_targets >= 0).astype(int)
        y_pred = (sent_preds >= 0).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    labels = ["Tiêu cực", "Tích cực"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels, xlabel="Dự đoán", ylabel="Thực tế", title="Confusion Matrix (Sentiment)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_tsne(features: np.ndarray, sent_targets: np.ndarray, title: str, out_path: str):
    if len(features) < 6:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    perplexity = min(30, max(3, len(features) // 3))
    emb = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(features)
    y_bin = (sent_targets >= 0).astype(int)

    fig, ax = plt.subplots(figsize=(6, 5))
    for cls_id, name, color in [(0, "Tiêu cực", "#d9534f"), (1, "Tích cực", "#2e86de")]:
        idx = y_bin == cls_id
        if np.any(idx):
            ax.scatter(emb[idx, 0], emb[idx, 1], label=name, alpha=0.75, s=28, c=color)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
