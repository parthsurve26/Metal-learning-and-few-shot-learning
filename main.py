#!/usr/bin/env python3
import argparse
from train import train_model
from test import test_model

def main():
    p = argparse.ArgumentParser(description="Few-shot driver verification")
    p.add_argument("mode", choices=["train","test"], help="train or test")
    p.add_argument("--test_dir", default=".", help="Folder with X_Y_test100_pairs.pkl")
    args = p.parse_args()

    if args.mode == "train":
        train_model()
    else:
        test_model(args.test_dir)

if __name__ == "__main__":
    main()
