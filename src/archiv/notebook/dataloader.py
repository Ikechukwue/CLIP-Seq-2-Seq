from torch.utils.data import DataLoader
from torch.utils.data import default_collate
from proj25gr4.src.universal_general.dataset import CustomDataset
import pandas as pd
import torch
import sys
import os

# Make CLIP available
sys.path.append("/home/proj25gr4/CLIP")
import clip

# Load and filter data
df = pd.read_parquet("/data/langer/LAION/laion/bear.parquet")
df = df[df['caption'].str.contains("bear", case=False)]

# Prepare dataset and dataloader
dataset = CustomDataset(df, "/data/langer/LAION/laion/images")

def custom_collate(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)

dataloader = DataLoader(
    dataset,
    batch_size=8,  # smaller batch for clearer output
    shuffle=True,
    num_workers=4,
    drop_last=True,
    collate_fn=custom_collate
)

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Run only one batch for inspection
for batch in dataloader:
    if batch is None:
        continue
    images, tokens, ids = batch
    images = images.to(device)
    tokens = tokens.to(device)

    with torch.no_grad():
        image_features = model.encode_image(images)
        text_features = model.encode_text(tokens)

    print("✔️ Embedding successful!\n")
    print("Batch size:", len(ids))
    for i in range(min(5, len(ids))):  # print first 5 examples
        print(f"Sample ID: {ids[i]}")
        print(f"Caption: {df[df['sample_id'] == ids[i]]['caption'].values[0]}")
        print(f"Image feature (first 5 dims): {image_features[i][:5].cpu().numpy()}")
        print(f"Text  feature (first 5 dims): {text_features[i][:5].cpu().numpy()}")
        print("———")

    # Optionally: Check similarity (dot product of normalized vectors)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    similarity = (image_features @ text_features.T).cpu().numpy()

    print("\nCosine similarity matrix (image vs text features):")
    print(similarity[:5, :5])  # show 5x5 matrix

    break  # exit after first batch
