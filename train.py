from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, average_precision_score
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader
from models import HyNetCNN, HyNetLSTM, TrajDataset
from utils import plot_confusion_matrix, plot_metrics, plot_precision_recall_curve, set_seed, clean_dataset

set_seed(72)

# filename = clean_dataset() # To clean dataset
filename = "dataset.h5"
df = pd.read_hdf(filename, key="data")

train_df, test_df = train_test_split(df, test_size=0.2, random_state=72)

train_dataset = TrajDataset(train_df)
test_dataset = TrajDataset(test_df)

g = torch.Generator()
g.manual_seed(72)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def train(epochs, model):
    criterion = nn.BCEWithLogitsLoss()
    model_name = model.__class__.__name__

    if isinstance(model, HyNetLSTM):
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=8, factor=0.5
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    
    best_test_acc = 0.0
    patience_counter = 0
    patience = 18 if model_name=="HyNetLSTM" else 40

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for pos, vel, fft_amp, labels in train_loader:
            pos, vel, fft_amp, labels = pos.to(device), vel.to(device), fft_amp.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(pos, vel, fft_amp)

            loss = criterion(output, labels)
            loss.backward()
            
            max_norm = 5.0 if isinstance(model, HyNetLSTM) else 1.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            
            optimizer.step()

            running_loss += loss.item()
            predicted = (torch.sigmoid(output) > 0.5).float()
            total += labels.numel()
            correct += (predicted == labels).sum().item()

        if isinstance(model, HyNetLSTM):
            pass
        else:
            scheduler.step()
            
        train_acc = (correct / total) * 100.
        train_loss = running_loss/len(train_loader)
        
        model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for pos, vel, fft_amp, labels in test_loader:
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

        test_acc = 100. * test_correct / test_total
        avg_test_loss = test_loss / len(test_loader)
        current_lr = optimizer.param_groups[0]['lr']
        
        train_losses.append(train_loss)
        test_losses.append(avg_test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if isinstance(model, HyNetLSTM):
            old_lr = optimizer.param_groups[0]['lr']
            scheduler.step(test_acc)
            new_lr = optimizer.param_groups[0]['lr']
            if old_lr != new_lr:
                print(f"  → LR reduced: {old_lr:.6f} -> {new_lr:.6f}")
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        avg_precision = average_precision_score(all_labels, all_probs)
        
        tn, fp, fn, tp = confusion_matrix(all_labels, all_predictions).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        scheduler.step(test_acc)
        print(f"Epoch {epoch+1}/{epochs}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%, LR: {current_lr:.6f}")
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            patience_counter = 0
            print(f"  → New best test accuracy: {best_test_acc:.2f}%")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{patience})")
            if patience_counter >= patience:
                print(f"\n Early stopping triggered at epoch {epoch+1}")
                break


    torch.save(model.state_dict(), f'hynet_{model_name}_final.pth')
    
    print(f'\n{"="*60}')
    print(f'FINAL RESULTS (Epoch {epoch+1})')
    print(f'{"="*60}')
    print(f'Training:')
    print(f'  Loss: {train_loss:.4f}')
    print(f'  Accuracy: {train_acc:.2f}%')
    print(f'\nTest:')
    print(f'  Loss: {avg_test_loss:.4f}')
    print(f'  Accuracy: {test_acc:.2f}%')
    print(f'\nClassification Metrics:')
    print(f'  Precision: {precision:.4f}')
    print(f'  Recall (Sensitivity): {recall:.4f}')
    print(f'  Specificity: {specificity:.4f}')
    print(f'  F1-Score: {f1:.4f}')
    print(f'  Average Precision: {avg_precision:.4f}')
    print(f'\nConfusion Matrix:')
    print(f'  True Negatives:  {tn}')
    print(f'  False Positives: {fp}')
    print(f'  False Negatives: {fn}')
    print(f'  True Positives:  {tp}')
    print(f'{"="*60}')
    print("Final model saved!")
    cm = np.array([[tn, fp], [fn, tp]])
    plot_confusion_matrix(cm, class_names=["Benign", "Malicious"])
    plot_confusion_matrix(cm, class_names=["Benign", "Malicious"], title=f"{model_name} - Confusion Matrix")
    plot_metrics(train_losses, test_losses, train_accs, test_accs, model_name)
    plot_precision_recall_curve(all_labels, all_probs, model_name)

# Train LSTM model
model = HyNetLSTM().to(device)
train(100, model)

# Train CNN model
model = HyNetCNN().to(device)
train(100, model)