
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
import segmentation_models_pytorch as smp

from .data import MarsDataset, CLASSES, IGNORE, prepare_row


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------
# 1. CALCULATE CLASS WEIGHTS
# ---------------------------------------

def calculate_weights(rows, indices):

    counts = np.zeros(4, dtype=np.float64)

    for i in indices:

        _, mask = prepare_row(rows[int(i)])

        valid = mask[
            (mask >= 0) & (mask < 4)
        ]

        if len(valid) > 0:
            counts += np.bincount(
                valid,
                minlength=4
            )[:4]

    print("\nCLASS PIXEL COUNTS:")

    for name, count in zip(CLASSES, counts):
        print(f"{name}: {int(count)}")

    shares = counts / max(counts.sum(), 1)

    weights = 1.0 / np.sqrt(
        np.maximum(shares, 1e-6)
    )

    weights = np.clip(weights, 0.5, 5.0)
    weights = weights / weights.mean()

    print("\nCLASS WEIGHTS:")

    for name, weight in zip(CLASSES, weights):
        print(f"{name}: {weight:.3f}")

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ---------------------------------------
# 2. EVALUATE MODEL
# ---------------------------------------

def metrics(model, loader, device):

    cm = np.zeros((4, 4), dtype=np.int64)

    correct = 0
    total = 0

    model.eval()

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            pred = model(x).argmax(1)

            valid = (
                (y != IGNORE) &
                (y >= 0) &
                (y < 4)
            )

            if valid.any():

                yt = y[valid].cpu().numpy()
                yp = pred[valid].cpu().numpy()

                cm += np.bincount(
                    4 * yt + yp,
                    minlength=16
                ).reshape(4, 4)

                correct += int(
                    (pred[valid] == y[valid]).sum()
                )

                total += int(valid.sum())

    inter = np.diag(cm)

    union = (
        cm.sum(0) +
        cm.sum(1) -
        inter
    )

    iou = inter / np.maximum(union, 1)

    return {
        "iou_per_class": {
            name: float(value)
            for name, value in zip(CLASSES, iou)
        },
        "mean_iou": float(iou.mean()),
        "pixel_accuracy": float(
            correct / max(total, 1)
        )
    }


# ---------------------------------------
# 3. COLLECT TRAINING IMAGES
# ---------------------------------------

def collect_data(max_samples=120, max_scan=2000):

    print("\nLoading one AI4MARS training shard...")

    stream = load_dataset(
        "hassanjbara/AI4MARS",
        data_files={
            "train": "data/train-00000-of-00013.parquet"
        },
        split="train",
        streaming=True
    )

    rows = []

    scanned = 0

    print("\nReading records sequentially...")

    for row in stream:

        scanned += 1

        if row.get("label_mask") is not None:

            try:

                _, mask = prepare_row(row)

                valid = mask[
                    (mask >= 0) & (mask < 4)
                ]

                if len(valid) > 0:

                    rows.append(row)

                    if len(rows) % 10 == 0:
                        print(
                            "Usable images collected:",
                            len(rows)
                        )

                if len(rows) >= max_samples:
                    break

            except Exception as error:

                print(
                    "Skipping invalid image:",
                    error
                )

        if scanned >= max_scan:
            break

    print("\nDATA COLLECTION COMPLETED")

    print("Records scanned:", scanned)
    print("Usable images:", len(rows))

    if len(rows) < 30:

        raise RuntimeError(
            "Not enough labelled images found in this shard. "
            "We may need to use another shard."
        )

    return rows


# ---------------------------------------
# 4. MAIN TRAINING FUNCTION
# ---------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    parser.add_argument(
        "--size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=120
    )

    args = parser.parse_args()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("\nUsing device:", device)

    # Collect data
    rows = collect_data(
        max_samples=args.samples,
        max_scan=2000
    )

    # -----------------------------------
    # 5. SPLIT DATASET
    # -----------------------------------

    rng = np.random.default_rng(42)

    order = rng.permutation(len(rows))

    n_test = max(1, int(len(rows) * 0.15))
    n_val = max(1, int(len(rows) * 0.15))

    test_idx = order[:n_test]

    val_idx = order[
        n_test:n_test + n_val
    ]

    tr_idx = order[
        n_test + n_val:
    ]

    print("\nDATASET SPLIT")

    print("Training:", len(tr_idx))
    print("Validation:", len(val_idx))
    print("Testing:", len(test_idx))

    tr = MarsDataset(
        rows,
        tr_idx,
        args.size,
        True
    )

    va = MarsDataset(
        rows,
        val_idx,
        args.size,
        False
    )

    te = MarsDataset(
        rows,
        test_idx,
        args.size,
        False
    )

    # -----------------------------------
    # 6. DATA LOADERS
    # -----------------------------------

    tr_dl = DataLoader(
        tr,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )

    va_dl = DataLoader(
        va,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    te_dl = DataLoader(
        te,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # -----------------------------------
    # 7. CREATE MODEL
    # -----------------------------------

    weights = calculate_weights(
        rows,
        tr_idx
    ).to(device)

    print("\nCreating DeepLabV3+ model...")

    model = smp.DeepLabV3Plus(
        "resnet50",
        encoder_weights="imagenet",
        classes=4
    ).to(device)

    loss_fn = torch.nn.CrossEntropyLoss(
        weight=weights,
        ignore_index=IGNORE
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    # -----------------------------------
    # 8. TRAIN MODEL
    # -----------------------------------

    output_dir = ROOT / "artifacts"

    output_dir.mkdir(exist_ok=True)

    best = -1.0

    for epoch in range(args.epochs):

        model.train()

        losses = []

        for x, y in tr_dl:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            output = model(x)

            loss = loss_fn(output, y)

            loss.backward()

            optimizer.step()

            losses.append(loss.item())

        val_result = metrics(
            model,
            va_dl,
            device
        )

        train_loss = (
            float(np.mean(losses))
            if losses
            else 0.0
        )

        print(
            f"\nEpoch {epoch + 1}/{args.epochs}"
        )

        print(
            "Training loss:",
            round(train_loss, 4)
        )

        print(
            "Validation mIoU:",
            round(val_result["mean_iou"], 4)
        )

        if val_result["mean_iou"] > best:

            best = val_result["mean_iou"]

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "size": args.size
                },
                output_dir / "model.pt"
            )

            print("Best model saved!")

    # -----------------------------------
    # 9. TEST BEST MODEL
    # -----------------------------------

    print("\nEvaluating best model...")

    checkpoint = torch.load(
        output_dir / "model.pt",
        map_location=device
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    result = metrics(
        model,
        te_dl,
        device
    )

    result["training_samples"] = len(tr)
    result["validation_samples"] = len(va)
    result["test_samples"] = len(te)
    result["epochs"] = args.epochs

    # -----------------------------------
    # 10. SAVE RESULTS
    # -----------------------------------

    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2)
    )

    print("\nTRAINING COMPLETED!")

    print(
        "Model saved:",
        output_dir / "model.pt"
    )

    print(
        "Metrics saved:",
        output_dir / "metrics.json"
    )

    print("\nFINAL RESULTS:")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
