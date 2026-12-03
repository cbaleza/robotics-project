import argparse
import csv
import os
import random

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision import transforms


CLASSES = [
    "ADDITIONAL_VIEW_REQUIRED",
    "SUFFICIENT_VIEW",
]

DEFAULT_MANIFEST = os.path.expanduser(
    "~/CPMR3/ros2_ws/experiment_data/mobilenet_consolidated_001/manifest.csv"
)

DEFAULT_CHECKPOINT = os.path.expanduser(
    "~/CPMR3/ros2_ws/experiment_data/mobilenet_viewpoint_v1.pt"
)

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class ViewpointDataset(Dataset):
    def __init__(self, manifest_path):
        self.records = []

        with open(manifest_path, newline="") as file:
            reader = csv.DictReader(file)

            required = {"rgb_path", "label"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(
                    "Manifest must contain rgb_path and label columns"
                )

            for row in reader:
                label = row["label"].strip()

                if label not in CLASSES:
                    raise ValueError(f"Unexpected label: {label}")

                image_path = os.path.expanduser(row["rgb_path"])

                if not os.path.isfile(image_path):
                    raise FileNotFoundError(image_path)

                self.records.append({
                    "image_path": image_path,
                    "label": CLASSES.index(label),
                    "scene_id": row.get("scene_id", ""),
                    "capture_id": row.get("capture_id", ""),
                })

        if not self.records:
            raise ValueError("The manifest contains no accepted captures")

        counts = [0] * len(CLASSES)
        for record in self.records:
            counts[record["label"]] += 1

        if any(count == 0 for count in counts):
            raise ValueError("Both classes must be present in the dataset")

        print(f"Loaded captures: {len(self.records)}")
        for name, count in zip(CLASSES, counts):
            print(f"  {name}: {count}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["image_path"]) as image:
            image = image.convert("RGB")
            image = IMAGE_TRANSFORM(image)

        return image, record["label"]


def create_model(pretrained):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)

    # Freeze the pretrained image feature extractor.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Replace the original 1000-class output with two viewpoint classes.
    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, len(CLASSES))

    return model


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = ViewpointDataset(args.manifest)

    counts = np.bincount(
        [record["label"] for record in dataset.records],
        minlength=len(CLASSES),
    )

    # Inverse-frequency class weights.
    class_weights = len(dataset) / (len(CLASSES) * counts)
    class_weights = torch.tensor(
        class_weights, dtype=torch.float32
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Training device:", device)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    model = create_model(pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=args.learning_rate,
    )

    model.train()

    for epoch in range(args.epochs):
        total_loss = 0.0
        total_samples = 0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / total_samples

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} "
            f"- training loss: {average_loss:.4f}"
        )

    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "classes": CLASSES,
        "architecture": "MobileNetV2",
        "input_size": 224,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "manifest": os.path.abspath(args.manifest),
        "training_captures": len(dataset),
        "class_counts": counts.tolist(),
        "epochs": args.epochs,
    }

    os.makedirs(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        exist_ok=True,
    )

    torch.save(checkpoint, args.checkpoint)

    print("\nModel saved:", args.checkpoint)
    print("Training completed.")
    print(
        "WARNING: Training loss is not a measure of "
        "generalization or test performance."
    )


def predict(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("classes") != CLASSES:
        raise ValueError("Checkpoint class definitions do not match")

    model = create_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    image_paths = args.images

    if args.manifest:
        dataset = ViewpointDataset(args.manifest)
        image_paths = [
            record["image_path"] for record in dataset.records
        ]

    if not image_paths:
        raise ValueError("Provide image paths or a manifest")

    print("Inference device:", device)

    for image_path in image_paths:
        image_path = os.path.expanduser(image_path)

        with Image.open(image_path) as source:
            image = IMAGE_TRANSFORM(source.convert("RGB")).unsqueeze(0)

        image = image.to(device)

        with torch.no_grad():
            probabilities = torch.softmax(model(image), dim=1)[0]

        predicted_index = int(torch.argmax(probabilities).item())
        predicted_label = CLASSES[predicted_index]

        print(f"\nImage: {image_path}")
        print("Prediction:", predicted_label)
        for index, name in enumerate(CLASSES):
            print(f"  {name}: {probabilities[index].item():.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="MobileNetV2 viewpoint sufficiency prototype"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
    )
    train_parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
    )
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )
    train_parser.add_argument("--seed", type=int, default=42)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
    )
    predict_parser.add_argument("--manifest")
    predict_parser.add_argument("images", nargs="*")

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)


if __name__ == "__main__":
    main()
