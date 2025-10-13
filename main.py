import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, average_precision_score, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from utils import set_seed, clean_dataset
from models import HyNetCNN, HyNetLSTM, TrajDataset

def plot_confusion_matrix(cm, class_names, title="Confusion Matrix"):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.tight_layout()
    plt.savefig('images/confusion_matrix.png')
    plt.close()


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
    plt.savefig('images/precision_recall_curve.png')
    plt.close()

def validate(model, dataloader, device):
    criterion = nn.BCEWithLogitsLoss()
    model.eval()

    test_correct = 0
    test_total = 0
    test_loss = 0.0
    all_predictions = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for pos, vel, fft_amp, labels in dataloader:
            pos, vel, fft_amp, labels = pos.to(device), vel.to(device), fft_amp.to(device), labels.to(device)
            outputs = model(pos, vel, fft_amp)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            
            test_total += labels.numel()
            test_correct += (predicted == labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
            all_probs.extend(probs.cpu().numpy().flatten())

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = 100. * test_correct / test_total
    avg_test_loss = test_loss / len(dataloader)
    precision = precision_score(all_labels, all_predictions, zero_division=0)
    recall = recall_score(all_labels, all_predictions, zero_division=0)
    f1 = f1_score(all_labels, all_predictions, zero_division=0)
    avg_precision = average_precision_score(all_labels, all_probs)
    
    tn, fp, fn, tp = confusion_matrix(all_labels, all_predictions).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    print(f'\n{"="*60}')
    print(f'VALIDATION RESULTS')
    print(f'{"="*60}')
    print(f'  Loss: {avg_test_loss:.4f}')
    print(f'  Accuracy: {accuracy:.2f}%')
    print(f'  Precision: {precision:.4f}')
    print(f'  Recall (Sensitivity): {recall:.4f}')
    print(f'  Specificity: {specificity:.4f}')
    print(f'  F1-Score: {f1:.4f}')
    print(f'  Average Precision (AP): {avg_precision:.4f}')
    print(f'\nConfusion Matrix:')
    print(f'  True Negatives:  {tn}')
    print(f'  False Positives: {fp}')
    print(f'  False Negatives: {fn}')
    print(f'  True Positives:  {tp}')
    print(f'{"="*60}')

    cm = np.array([[tn, fp], [fn, tp]])
    plot_confusion_matrix(cm, class_names=["0", "1"])
    plot_precision_recall_curve(all_labels, all_probs, model.__class__.__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate trained model on dataset")
    parser.add_argument("--model", type=str, required=True,
                        help="Model type: 'cnn' or 'lstm'")
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to saved model weights (.pth file)")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to dataset HDF5 file (dataset_pandas.h5)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for evaluation")

    args = parser.parse_args()

    set_seed(72)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    filename = clean_dataset(args.dataset)
    df = pd.read_hdf(filename, key="data")
    dataset = TrajDataset(df)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    if args.model.lower() == "cnn":
        model = HyNetCNN()
    elif args.model.lower() == "lstm":
        model = HyNetLSTM()
    else:
        raise ValueError("Invalid model type. Choose 'cnn' or 'lstm'.")

    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device)
    print(f"Loaded model weights from: {args.weights}")

    validate(model, dataloader, device)
