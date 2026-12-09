
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights


# =====================================================
# CONFIGURATION
# =====================================================

STUDENT_ID = "FA23-BCS-095"
MODEL_VERSION = "resnet50-food101-v1"

INPUT_ROOT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")

IMAGE_DIR = (
    INPUT_ROOT / "datasets/dansbecker/food-101/"
    "food-101/food-101/images"
)

TRAIN_FILE = (
    INPUT_ROOT / "datasets/syedaomamah/"
    "food101-splits-fa23-bcs-095/train.txt"
)

TEST_FILE = (
    INPUT_ROOT / "datasets/syedaomamah/"
    "food101-splits-fa23-bcs-095/test.txt"
)

FIRST_RUN_EPOCHS = 15
RETRAIN_EPOCHS = 5
REPLAY_IMAGE_COUNT = 30000

BATCH_SIZE = 128
NUM_WORKERS = 4
IMAGE_SIZE = 224
SEED = 42


# =====================================================
# FIND DATASETS BY THEIR ACTUAL MOUNTED FILES
# =====================================================

def find_input_file(filename):
    matches = list(INPUT_ROOT.rglob(filename))

    if not matches:
        return None

    return matches[0]


def find_batch_file():
    matches = list(INPUT_ROOT.rglob("batch_*.csv"))

    if not matches:
        return None

    # Natural ordering: batch_2 before batch_10.
    matches.sort(
        key=lambda p: (
            int(p.stem.split("_")[-1])
            if p.stem.split("_")[-1].isdigit()
            else -1
        )
    )

    return matches[-1]


def discover_inputs():

    print("\n========== KAGGLE INPUT DIAGNOSTICS ==========")

    if not INPUT_ROOT.exists():
        raise RuntimeError("Kaggle input directory is missing.")

    for path in INPUT_ROOT.iterdir():
        print("MOUNTED:", path)

    # Find checkpoint independently of the assumed mount path.
    checkpoint = find_input_file("model.pt")
    checkpoint_metrics = find_input_file("metrics.json")

    # Find batch CSV independently of the assumed mount path.
    batch_csv = find_batch_file()

    print("CHECKPOINT:", checkpoint)
    print("CHECKPOINT METRICS:", checkpoint_metrics)
    print("BATCH CSV:", batch_csv)

    print("==============================================\n")

    # Verify the original Food-101 and split datasets.
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Food-101 images directory not found: {IMAGE_DIR}"
        )

    if not TRAIN_FILE.is_file():
        raise FileNotFoundError(
            f"train.txt not found: {TRAIN_FILE}"
        )

    if not TEST_FILE.is_file():
        raise FileNotFoundError(
            f"test.txt not found: {TEST_FILE}"
        )

    # Both must exist for a retraining run.
    if checkpoint is not None and batch_csv is None:
        raise RuntimeError(
            "Checkpoint found but no batch CSV found. "
            "Refusing to run initial training."
        )

    if checkpoint is None and batch_csv is not None:
        raise RuntimeError(
            "Batch found but checkpoint model.pt is missing. "
            "Refusing to train an incorrect model."
        )

    return checkpoint, checkpoint_metrics, batch_csv


# =====================================================
# TRANSFORMS
# =====================================================

def make_transforms():

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    return train_transform, test_transform


# =====================================================
# READ SPLITS
# =====================================================

def read_split(path):

    with open(path, encoding="utf-8") as f:
        return [
            line.strip()
            for line in f
            if line.strip()
        ]


# =====================================================
# FOOD-101 TRAIN / TEST DATASET
# =====================================================

class Food101Dataset(Dataset):

    def __init__(self, image_ids, class_to_idx, transform):

        self.samples = []
        self.transform = transform

        for image_id in image_ids:

            class_name = image_id.split("/")[0]

            if class_name not in class_to_idx:
                raise ValueError(
                    f"Unknown class: {class_name}"
                )

            relative = (
                image_id
                if Path(image_id).suffix
                else image_id + ".jpg"
            )

            image_path = IMAGE_DIR / relative

            self.samples.append(
                (image_path, class_to_idx[class_name])
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        with Image.open(path) as image:
            image = image.convert("RGB")

        return self.transform(image), label


# =====================================================
# NEW BATCH CSV DATASET
# =====================================================

class BatchDataset(Dataset):

    def __init__(self, csv_path, class_to_idx, transform):

        self.samples = []
        self.transform = transform

        with open(
            csv_path,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            reader = csv.DictReader(f)

            required = {"image_id", "label"}

            if not required.issubset(
                set(reader.fieldnames or [])
            ):
                raise ValueError(
                    "Batch CSV must contain image_id,label"
                )

            for row_number, row in enumerate(reader, start=2):

                image_id = row["image_id"].strip()
                label_name = row["label"].strip()

                if not image_id or not label_name:
                    raise ValueError(
                        f"Empty value in CSV row {row_number}"
                    )

                if label_name not in class_to_idx:
                    raise ValueError(
                        f"Unknown CSV label: {label_name}"
                    )

                relative = (
                    image_id
                    if Path(image_id).suffix
                    else image_id + ".jpg"
                )

                image_path = IMAGE_DIR / relative

                if not image_path.is_file():
                    raise FileNotFoundError(image_path)

                # Always use the CSV label.
                self.samples.append(
                    (image_path, class_to_idx[label_name])
                )

        if not self.samples:
            raise RuntimeError("Batch CSV contains no images.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        with Image.open(path) as image:
            image = image.convert("RGB")

        return self.transform(image), label


# =====================================================
# MODEL
# =====================================================

def build_model(checkpoint, device):

    if checkpoint is not None:

        print("Loading saved Food-101 checkpoint:", checkpoint)

        model = models.resnet50(weights=None)

        model.fc = nn.Linear(
            model.fc.in_features,
            101
        )

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state)

    else:

        print("Loading ImageNet-pretrained ResNet-50")

        model = models.resnet50(
            weights=ResNet50_Weights.DEFAULT
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            101
        )

    model = model.to(device)

    return nn.DataParallel(
        model,
        device_ids=[0, 1]
    )


# =====================================================
# EVALUATION
# =====================================================

def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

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

    if total == 0:
        raise RuntimeError("Test dataset is empty.")

    return correct / total


# =====================================================
# MAIN
# =====================================================

def main():

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.set_num_threads(1)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    gpu_count = torch.cuda.device_count()

    print(f"GPU_COUNT={gpu_count}", flush=True)

    for i in range(gpu_count):
        print(
            f"GPU {i}: {torch.cuda.get_device_name(i)}",
            flush=True
        )

    if gpu_count != 2:
        raise RuntimeError(
            f"Expected T4 x2, found {gpu_count} GPUs."
        )

    checkpoint, checkpoint_metrics, batch_csv = (
        discover_inputs()
    )

    train_ids = read_split(TRAIN_FILE)
    test_ids = read_split(TEST_FILE)

    class_names = sorted(
        p.name for p in IMAGE_DIR.iterdir()
        if p.is_dir()
    )

    if len(class_names) != 101:
        raise RuntimeError(
            f"Expected 101 classes, found {len(class_names)}"
        )

    class_to_idx = {
        name: i for i, name in enumerate(class_names)
    }

    train_transform, test_transform = make_transforms()

    # -------------------------------------------------
    # RETRAINING: checkpoint + new batch + 30k replay
    # -------------------------------------------------

    if checkpoint is not None:

        print(
            f"RETRAINING MODE: {batch_csv.stem}",
            flush=True
        )

        with open(batch_csv, newline="", encoding="utf-8-sig") as f:
            batch_count = sum(1 for _ in csv.DictReader(f))

        replay_ids = random.sample(
            train_ids,
            min(REPLAY_IMAGE_COUNT, len(train_ids))
        )

        batch_dataset = BatchDataset(
            batch_csv,
            class_to_idx,
            train_transform
        )

        replay_dataset = Food101Dataset(
            replay_ids,
            class_to_idx,
            train_transform
        )

        training_dataset = ConcatDataset([
            batch_dataset,
            replay_dataset
        ])

        epochs = RETRAIN_EPOCHS
        trained_on_batch = batch_csv.stem

        print("New batch images:", batch_count)
        print("Replay images:", len(replay_dataset))

    # -------------------------------------------------
    # FIRST TRAINING: ImageNet weights + all train.txt
    # -------------------------------------------------

    else:

        if batch_csv is not None:
            raise RuntimeError("Unexpected batch without checkpoint.")

        print(
            "INITIAL TRAINING MODE: using all train.txt",
            flush=True
        )

        training_dataset = Food101Dataset(
            train_ids,
            class_to_idx,
            train_transform
        )

        epochs = FIRST_RUN_EPOCHS
        trained_on_batch = "none"

    print("Training images:", len(training_dataset), flush=True)
    print("Epochs:", epochs, flush=True)

    train_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )

    test_dataset = Food101Dataset(
        test_ids,
        class_to_idx,
        test_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    device = torch.device("cuda:0")

    model = build_model(checkpoint, device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001 if checkpoint is not None else 0.01,
        momentum=0.9,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    scaler = torch.amp.GradScaler("cuda")

    start_time = time.time()

    # -------------------------------------------------
    # TRAINING LOOP
    # -------------------------------------------------

    for epoch in range(epochs):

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

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()
        torch.cuda.synchronize()

        elapsed = (time.time() - epoch_start) / 60

        average_loss = (
            running_loss / max(1, len(train_loader))
        )

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Loss: {average_loss:.4f} "
            f"| Time: {elapsed:.2f} min",
            flush=True
        )

    current_training_minutes = (
        time.time() - start_time
    ) / 60

    # -------------------------------------------------
    # TEST EVALUATION
    # -------------------------------------------------

    accuracy = evaluate(
        model,
        test_loader,
        device
    )

    # -------------------------------------------------
    # SAVE MODEL
    # -------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        model.module.state_dict(),
        OUTPUT_DIR / "model.pt"
    )

    # Preserve the original Part-I training metadata.
    if checkpoint is not None:

        if checkpoint_metrics is None:
            raise RuntimeError(
                "Checkpoint metrics.json is missing."
            )

        with open(
            checkpoint_metrics,
            encoding="utf-8"
        ) as f:
            old_metrics = json.load(f)

        reported_gpus = old_metrics["gpus"]
        reported_train_minutes = old_metrics["train_minutes"]

    else:

        reported_gpus = gpu_count
        reported_train_minutes = round(
            current_training_minutes,
            2
        )

    metrics = {
        "accuracy": accuracy,
        "model_version": (
            f"build-{__import__('os').environ.get('BUILD_NUMBER', 'initial')}"
            if checkpoint is not None
            else MODEL_VERSION
        ),
        "trained_on_batch": trained_on_batch,
        "gpus": reported_gpus,
        "train_minutes": reported_train_minutes,
        "student_id": STUDENT_ID
    }

    with open(
        OUTPUT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    print("TRAINING_COMPLETED", flush=True)
    print(f"TEST_TOP1_ACCURACY={accuracy:.6f}", flush=True)
    print(
        f"CURRENT_RUN_TRAIN_MINUTES={current_training_minutes:.2f}",
        flush=True
    )
    print("METRICS=" + json.dumps(metrics), flush=True)
    print("Saved model.pt and metrics.json", flush=True)


if __name__ == "__main__":
    main()
