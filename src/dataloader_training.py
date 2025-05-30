from torch.utils.data import DataLoader, default_collate
from dataset import CustomDataset
import pandas as pd
import torch
import sys
import os
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", message="Palette images with Transparency expressed in bytes should be converted to RGBA images")
# Make CLIP available
sys.path.append("/home/proj25gr4/CLIP")
import clip
from clip.model import CLIP
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(log_dir="./runs/clip_captioning")


# Load and filter data
df = pd.read_parquet("/data/langer/LAION/laion/bear.parquet")
df = df[df['caption'].str.contains("bear", case=False)]

# create small subset for testing TODO auskommentieren, wenn fertig!
#df = df.sample(n=250, random_state=42)

# Prepare dataset and dataloader
dataset = CustomDataset(df, "/data/langer/LAION/laion/images")

def custom_collate(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)

dataloader = DataLoader(
    dataset,
    batch_size=64, #TODO meeeehr
    shuffle=True,
    num_workers=4,
    drop_last=True,
    collate_fn=custom_collate
)

# initalise CLIP-Model (TODO ggf Werte anpassen)
device = "cuda" if torch.cuda.is_available() else "cpu"
#device = "cpu"
#print(device)
model = CLIP(
    embed_dim=512,
    image_resolution=224,
    vision_layers=12, #TODO evtl mit ResNet?
    vision_width=768,
    vision_patch_size=32,
    context_length=77,
    vocab_size=49408,
    transformer_width=512,
    transformer_heads=8,
    transformer_layers=12
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.2)

print("Start Training\n")
epochs = 50

for epoch in range(epochs):
    model.train()
    loss_sum = 0.0

    total_correct_i2t = 0
    total_correct_t2i = 0
    total_samples = 0

    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")):
        if batch is None:
            continue
        images, tokens, ids = batch
        images = images.to(device)
        tokens = tokens.to(device)

        # Feature extraction
        image_features = model.encode_image(images)
        text_features = model.encode_text(tokens)

        # Normalize features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Cosine similarities
        logits_per_image = image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # Contrastive loss
        labels = torch.arange(images.size(0), device=device)
        loss_img = torch.nn.functional.cross_entropy(logits_per_image, labels)
        loss_txt = torch.nn.functional.cross_entropy(logits_per_text, labels)
        loss = (loss_img + loss_txt) / 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()

        # Accuracy/Recall@1 calculation
        with torch.no_grad():
            preds_i2t = torch.argmax(logits_per_image, dim=1)
            preds_t2i = torch.argmax(logits_per_text, dim=1)
            total_correct_i2t += (preds_i2t == labels).sum().item()
            total_correct_t2i += (preds_t2i == labels).sum().item()
            total_samples += images.size(0)

    mean_loss = loss_sum / len(dataloader)
    epoch_recall_i2t = total_correct_i2t / total_samples
    epoch_recall_t2i = total_correct_t2i / total_samples

    print(f"Epoch {epoch+1}/{epochs} - Loss: {mean_loss:.4f}")
    print(f"Recall@1 I→T: {epoch_recall_i2t*100:.2f}% | T→I: {epoch_recall_t2i*100:.2f}%\n")

print("\nTraining abgeschlossen!")
          

# Save trained Model
torch.save(model.state_dict(), "./models/clip_trained.pth") #TODO absoluter Pfad
print("Modell gespeichert als clip_trained.pth")

# Create Embeddings

model.eval()
with torch.no_grad():
    for images, tokens, ids in dataloader:
        images = images.to(device)
        tokens = tokens.to(device)

        # Encode images and text
        image_features = model.encode_image(images)
        text_features = model.encode_text(tokens)

        # Normalize features (L2 norm)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        break  # Only run on the first batch


# TODO embeddings speichern??