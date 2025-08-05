#!/usr/bin/env python3
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from model import SiameseLSTM
import pickle
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SiameseDataset(Dataset):
    def __init__(self, pairs, labels):
        self.pairs  = pairs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.pairs[idx]
        y = self.labels[idx]
        return torch.tensor(x, dtype=torch.float), torch.tensor(y, dtype=torch.float)

def load_data(filename='X_Y_train400_pairs.pkl'):
    with open(filename, 'rb') as f:
        d = pickle.load(f)
    return d['pairs'], d['labels']

def train_epoch(model, optimizer, criterion, loader):
    model.train()
    tot_loss, tot_corr, tot_samples = 0, 0, 0
    for x, y in tqdm(loader, desc="Training"):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        preds = (out >= 0.5).float()
        tot_corr   += (preds == y).sum().item()
        tot_loss   += loss.item() * x.size(0)
        tot_samples+= x.size(0)
    return tot_loss / tot_samples, tot_corr / tot_samples

def eval_acc(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Evaluating"):
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = (out >= 0.5).float()
            correct += (preds == y).sum().item()
            total   += x.size(0)
    return correct / total

def train_model():
    # Hyperparameters
    bs, lr, epochs = 128, 1e-3, 100

    # Load & split data
    pairs, labels = load_data()
    Xtr, Xv, ytr, yv = train_test_split(pairs, labels, test_size=0.2, random_state=42)

    train_loader = DataLoader(SiameseDataset(Xtr, ytr), batch_size=bs, shuffle=True)
    val_loader   = DataLoader(SiameseDataset(Xv,   yv), batch_size=bs, shuffle=False)

    _, _, seq_len, feat_dim = pairs.shape
    hidden_dim = 128
    model   = SiameseLSTM(input_dim=feat_dim, hidden_dim=hidden_dim).to(device)
    crit    = nn.BCELoss()
    opt     = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    # Lists for learning curves
    train_losses, train_accs, val_accs = [], [], []

    for e in range(1, epochs + 1):
        print(f"Epoch {e}/{epochs}")
        tr_loss, tr_acc = train_epoch(model, opt, crit, train_loader)
        val_acc = eval_acc(model, val_loader)

        # Record metrics
        train_losses.append(tr_loss)
        train_accs.append(tr_acc)
        val_accs.append(val_acc)

        print(f"  Train loss={tr_loss:.4f}, Train acc={tr_acc:.4f}, Val acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pt")
            print(f"  ↳ Saved best_model.pt (val_acc={best_acc:.4f})")

    print("Training complete.")

    # Save metrics for plotting
    np.savez(
        'metrics.npz',
        train_losses=np.array(train_losses),
        train_accs=np.array(train_accs),
        val_accs=np.array(val_accs)
    )
