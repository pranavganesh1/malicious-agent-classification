import random

import h5py
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix"):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_metrics(train_losses, test_losses, train_accs, test_accs, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Loss plot
    axes[0].plot(train_losses, label='Train Loss', color='blue')
    axes[0].plot(test_losses, label='Test Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{model_name} - Loss vs Epoch')
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy plot
    axes[1].plot(train_accs, label='Train Accuracy', color='blue')
    axes[1].plot(test_accs, label='Test Accuracy', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title(f'{model_name} - Accuracy vs Epoch')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


def plot_precision_recall_curve(y_true, y_scores, model_name):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2,
             label=f'Precision-Recall curve (AP = {avg_precision:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'{model_name} - Precision-Recall Curve')
    plt.legend()
    plt.grid(True)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.show()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def clean_dataset(dataset="dataset.h5"):
    rows = []
    with h5py.File(dataset, "r") as f:
        dataset_group = f["dataset"]
        labels = f["labels/labels"][:]
        for i, label in enumerate(labels):
            sample = dataset_group[f"sample_{i}"]
            pos = sample["pos"][:]
            vel = sample["vel"][:]
            fft_amp = sample["fft_amp"][:]
            rows.append({"pos": pos, "vel": vel, "fft_amp": fft_amp, "label": label})

    df = pd.DataFrame(rows)
    filename = f"{dataset[:-3]}_pandas.h5"
    df.to_hdf(filename, key="data", mode="w")
    return filename
