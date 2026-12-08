
import json
import time
import random
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from PIL import Image


# ---------------- CONFIGURATION ----------------

STUDENT_ID = "FA23-BCS-095"
MODEL_VERSION = "resnet50-food101-v1"

IMAGE_DIR = Path(
    "/kaggle/input/datasets/dansbecker/food-101/"
    "food-101/food-101/images"
)

TRAIN_FILE = Path(
    "/kaggle/input/datasets/syedaomamah/"
    "food101-splits-fa23-bcs-095/train.txt"
)

TEST_FILE = Path(
    "/kaggle/input/datasets/syedaomamah/"
    "food101-splits-fa23-bcs-095/test.txt"
)

OUTPUT_DIR = Path("/kaggle/working")

EPOCHS = 15
BATCH_SIZE = 128  # 64 images per GPU across 2 GPUs
NUM_WORKERS = 4
IMAGE_SIZE = 224


# ---------------- DATASET ----------------

class Food101Dataset(Dataset):

    def __init__(self, split_file, transform):

        self.transform = transform
        self.samples = []

        classes = sorted(
            p.name for p in IMAGE_DIR.iterdir()
            if p.is_dir()
        )

        self.class_to_idx = {
            name: index
            for index, name in enumerate(classes)
        }

        with open(split_file, "r") as f:

            for line in f:

                item = line.strip()

                if not item:
                    continue

                if not item.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    item += ".jpg"

                class_name = item.split("/")[0]

                image_path = IMAGE_DIR / item

                label = self.class_to_idx[class_name]

                self.samples.append(
                    (image_path, label)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        return image, label


# ---------------- TRANSFORMS ----------------

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(IMAGE_SIZE),

    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


test_transform = transforms.Compose([

    transforms.Resize(256),

    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ---------------- TRAINING ----------------

def train_worker():

    torch.set_num_threads(1)

    torch.manual_seed(42)
    random.seed(42)

    device = torch.device("cuda:0")

    gpu_count = torch.cuda.device_count()

    # Load training dataset.
    train_dataset = Food101Dataset(
        TRAIN_FILE,
        train_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )

    # Load pretrained ResNet-50.
    model = models.resnet50(
        weights=ResNet50_Weights.DEFAULT
    )

    # Replace final layer for 101 Food-101 classes.
    model.fc = nn.Linear(
        model.fc.in_features,
        101
    )

    model = model.to(device)

    # Use both Tesla T4 GPUs.
    model = nn.DataParallel(
        model,
        device_ids=[0, 1]
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01,
        momentum=0.9,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    scaler = torch.amp.GradScaler("cuda")

    training_start = time.time()

    # ---------------- TRAINING LOOP ----------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        epoch_start = time.time()

        for images, labels in train_loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

            running_loss += loss.item()

        scheduler.step()

        torch.cuda.synchronize()

        epoch_time = time.time() - epoch_start

        average_loss = (
            running_loss / len(train_loader)
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f} "
            f"| Time: {epoch_time / 60:.2f} min",
            flush=True
        )

    training_minutes = (
        time.time() - training_start
    ) / 60

    # ---------------- TEST EVALUATION ----------------

    model.eval()

    test_dataset = Food101Dataset(
        TEST_FILE,
        test_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    accuracy = correct / total

    # ---------------- SAVE MODEL ----------------

    torch.save(
        model.module.state_dict(),
        OUTPUT_DIR / "model.pt"
    )

    metrics = {

        "accuracy": accuracy,

        "model_version": MODEL_VERSION,

        "trained_on_batch": "none",

        "gpus": gpu_count,

        "train_minutes": round(
            training_minutes,
            2
        ),

        "student_id": STUDENT_ID
    }

    with open(
        OUTPUT_DIR / "metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print("\nTraining completed!")

    print("Test accuracy:", accuracy)

    print(
        "Training minutes:",
        round(training_minutes, 2)
    )

    print("Metrics:", metrics)

    print("Saved model.pt and metrics.json")


# ---------------- MAIN ----------------

def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is not available."
        )

    gpu_count = torch.cuda.device_count()

    if gpu_count != 2:

        raise RuntimeError(
            f"Expected 2 GPUs, but found {gpu_count}."
        )

    if not TRAIN_FILE.exists() or not TEST_FILE.exists():

        raise FileNotFoundError(
            "Personal train.txt or test.txt was not found."
        )

    if not IMAGE_DIR.exists():

        raise FileNotFoundError(
            "Food-101 image directory was not found."
        )

    print("Using GPUs:")

    for i in range(gpu_count):

        print(torch.cuda.get_device_name(i))

    print(
        "Downloading/checking pretrained ResNet-50 weights..."
    )

    ResNet50_Weights.DEFAULT.get_state_dict(
        progress=True,
        check_hash=True
    )

    print("Starting training on both GPUs...")

    train_worker()


if __name__ == "__main__":

    main()
