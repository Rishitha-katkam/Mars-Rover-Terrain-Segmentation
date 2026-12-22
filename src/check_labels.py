
import numpy as np
from datasets import load_dataset

print("Loading AI4MARS dataset...")

dataset = load_dataset(
    "hassanjbara/AI4MARS",
    split="train",
    streaming=True
)

checked = 0

for row in dataset:

    if row.get("label_mask") is None:
        continue

    mask = np.asarray(row["label_mask"])

    print("\nImage:", checked + 1)
    print("Mask shape:", mask.shape)
    print("Unique label values:", np.unique(mask))
    
    checked += 1

    if checked >= 10:
        break

print("\nLabel inspection completed!")
