#!/usr/bin/env python3
import os
import pickle
import numpy as np
from tqdm import tqdm
import argparse

def read_feature_pickle(fname='train400_feature_all.pkl'):
    base = os.path.dirname(os.path.realpath(__file__))
    path = os.path.join(base, fname)
    with open(path, 'rb') as f:
        return pickle.load(f)

def generate_pairs(data, total_pairs=20000):
    half = total_pairs // 2
    drivers = list(data.keys())
    pos, neg = [], []

    with tqdm(total=half, desc="Positive pairs") as pbar:
        while len(pos) < half:
            d = np.random.choice(drivers)
            trajs = data[d]
            if len(trajs) < 2: continue
            i,j = np.random.choice(len(trajs), 2, replace=False)
            pos.append([trajs[i], trajs[j]])
            pbar.update(1)

    with tqdm(total=half, desc="Negative pairs") as pbar:
        while len(neg) < half:
            d1, d2 = np.random.choice(drivers, 2, replace=False)
            t1, t2 = data[d1], data[d2]
            if not t1 or not t2: continue
            i, j = np.random.randint(len(t1)), np.random.randint(len(t2))
            neg.append([t1[i], t2[j]])
            pbar.update(1)

    pairs = np.array(pos + neg)
    labels = np.array([1]*half + [0]*half)
    perm = np.random.permutation(total_pairs)
    return pairs[perm], labels[perm]

def save_pairs(pairs, labels, out='X_Y_train400_pairs.pkl'):
    with open(out, 'wb') as f:
        pickle.dump({'pairs': pairs, 'labels': labels}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {pairs.shape[0]} pairs → {out}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input',  default='train400_feature_all.pkl')
    p.add_argument('--pairs', type=int, default=20000)
    p.add_argument('--output', default='X_Y_train400_pairs.pkl')
    args = p.parse_args()

    data = read_feature_pickle(args.input)
    pairs, labels = generate_pairs(data, args.pairs)
    print(f"pairs.shape={pairs.shape}, labels.shape={labels.shape}")
    save_pairs(pairs, labels, args.output)
