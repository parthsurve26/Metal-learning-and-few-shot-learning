#!/usr/bin/env python3
import os
import torch
from torch.utils.data import DataLoader, Dataset
from model import SiameseLSTM
import pickle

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

def load_data(filename):
    with open(filename, 'rb') as f:
        d = pickle.load(f)
    return d['pairs'], d['labels']

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = (out>=0.5).float()
            correct += (preds==y).sum().item()
            total   += x.size(0)
    return correct/total

def test_model(test_dir):
    test_file_pattern = os.path.join(test_dir, "X_Y_test100_pairs.pkl")
    pairs, labels = load_data(test_file_pattern)
    loader = DataLoader(SiameseDataset(pairs, labels), batch_size=64, shuffle=False)

    _,_,seq_len,feat_dim = pairs.shape
    hidden_dim = 128
    model = SiameseLSTM(input_dim=feat_dim, hidden_dim=hidden_dim).to(device)
    model.load_state_dict(torch.load("best_model.pt", map_location=device))

    acc = evaluate(model, loader)
    print(f"Accuracy={acc:.4f}")
