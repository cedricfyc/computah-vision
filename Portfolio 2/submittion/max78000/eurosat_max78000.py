"""Load the ten EuroSAT classes for Analog Devices ai8x-training.

Install this module under ai8x-training/datasets/. It provides the EuroSAT32
dataset with 32 x 32 inputs and the original train, validation, and test splits.
Its command-line entry point creates the prepared test input for ai8xize.py.

    python -m datasets.eurosat_max78000 EUROSAT /absolute/path/eurosat_sample.npy
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import ai8x
import numpy as np
from torchvision import datasets as vision_datasets, transforms


CLASSES = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)
SPLIT_SIZES = {"train": 18900, "val": 4050, "test": 4050}


def load_split(root, split, args):
    preprocessing = [transforms.Resize((32, 32))]
    if split == "train":
        preprocessing.extend([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()])
    preprocessing.extend([transforms.ToTensor(), ai8x.normalize(args=args)])

    dataset = vision_datasets.ImageFolder(root / split, transform=transforms.Compose(preprocessing))
    if tuple(dataset.classes) != CLASSES or len(dataset) != SPLIT_SIZES[split]:
        raise ValueError(f"Unexpected EuroSAT {split} split or class order in {root}.")
    return dataset


def eurosat_get_datasets(data, load_train=True, load_test=True):
    data_dir, args = data
    root = Path(data_dir)
    train = load_split(root, "train", args) if load_train else None
    # ai8x uses its second dataset for validation when --validation-split is 0.
    split = "test" if args.evaluate else "val"
    evaluation = load_split(root, split, args) if load_test else None
    return train, evaluation


datasets = [{
    "name": "EuroSAT32",
    "input": (3, 32, 32),
    "output": CLASSES,
    "loader": eurosat_get_datasets,
}]


def main():
    parser = argparse.ArgumentParser(description="Export one signed 8-bit validation input for synthesis.")
    parser.add_argument("dataset", type=Path, help="EuroSAT split root containing val/.")
    parser.add_argument("output", type=Path, help="Destination .npy file.")
    args = parser.parse_args()

    validation = load_split(args.dataset, "val", SimpleNamespace(act_mode_8bit=True))
    image, label = validation[0]
    np.save(args.output, image.numpy().astype(np.int64))
    print(f"Saved {args.output}. Sample ground truth is {CLASSES[label]} (class {label}).")


if __name__ == "__main__":
    main()
