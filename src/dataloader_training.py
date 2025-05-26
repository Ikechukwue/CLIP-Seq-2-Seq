from torch.utils.data import DataLoader
from dataset import CustomDataset
import pandas as pd
import torch
import sys
import os

# Make CLIP available
sys.path.append("/home/proj25gr4/CLIP")
import clip
from clip.model import CLIP

# Load and filter data
df = pd.read_parquet("/data/langer/LAION/laion/bear.parquet")
df = df[df['caption'].str.contains("bear", case=False)]

# create small subset for testing TODO auskommentieren, wenn fertig!
df = df.sample(n=250, random_state=42)

# Prepare dataset and dataloader
dataset = CustomDataset(df, "/data/langer/LAION/laion/images")

def custom_collate(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)

dataloader = DataLoader(
    dataset,
    batch_size=8,  # smaller batch for clearer output
    shuffle=True,
    num_workers=4,
    drop_last=True,
    collate_fn=custom_collate
)

# initalise CLIP-Model (TODO ggf Werte anpassen)
device = "cuda" if torch.cuda.is_available() else "cpu"
#device = "cpu"
print(device)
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

print("Start Training")
epochs = 10

for epoch in range(epochs):
    model.train()
    loss_sum = 0.0

    for batch_idx, batch in enumerate(dataloader):
        if batch is None:
            continue
        images, tokens, ids = batch
        images = images.to(device)
        tokens = tokens.to(device)

        # Feature extraction (representation of each modality)
        image_features = model.encode_image(images)
        text_features = model.encode_text(tokens)

        # normalize features (joint multimodal embedding)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # scaled pairwise cosine similiarities
        logits_per_image = image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # contrastive loss
        labels = torch.arange(images.size(0), device=device)
        loss_img = torch.nn.functional.cross_entropy(logits_per_image, labels)
        loss_txt = torch.nn.functional.cross_entropy(logits_per_text, labels)
        loss = (loss_img + loss_txt) / 2

        # compute gradients and update model weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()

        # print ouputs for inspection (first batch only)
        if batch_idx == 0:
            print("✔️ Embedding successful!\n")
            print("Batch size:", len(ids))
            for i in range(min(5, len(ids))):  # print first 5 examples
                print(f"Sample ID: {ids[i]}")
                print(f"Caption: {df[df['sample_id'] == ids[i]]['caption'].values[0]}")
                print(f"Image feature (first 5 dims): {image_features[i][:5].cpu().detach().numpy()}")
                print(f"Text  feature (first 5 dims): {text_features[i][:5].cpu().detach().numpy()}")
                print("———")

            similarity = (image_features @ text_features.T).cpu().detach().numpy()
            print("\nCosine similarity matrix (image vs text features):")
            print(similarity[:5, :5])  # show 5x5 matrix

    mean_loss = loss_sum / len(dataloader)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {mean_loss:.4f}")

print("Training abgeschlossen!")

# Save trained Model
torch.save(model.state_dict(), "./models/clip_trained.pth")
print("Modell gespeichert als clip_trained.pth")

# Create Embeddings
model.eval()
with torch.no_grad():
    for images, tokens, ids in dataloader:
        images = images.to(device)
        tokens = tokens.to(device)
        image_embeds = model.encode_image(images)     
        text_embeds = model.encode_text(tokens)    
        break  # exit after first batch

# TODO embeddings speichern??