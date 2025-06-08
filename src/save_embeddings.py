import torch
import os
import pandas as pd
from torch.utils.data import DataLoader, default_collate
from dataset import CustomDataset
from clip.model import CLIP
from tqdm import tqdm


model_path = "/home/proj25gr4/proj25gr4/models/best.pth"
parquet_path = "/data/langer/LAION/laion/bear.parquet"
image_dir = "/data/langer/LAION/laion/images"
output_path = "/home/proj25gr4/proj25gr/data/clip_embeddings.pth"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_parquet(parquet_path)
df = df[df['caption'].str.contains("bear", case=False)]

dataset = CustomDataset(df, image_dir)

def custom_collate(batch):  # remove broken images
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)

dataloader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=False,  # same order
    num_workers=4,
    drop_last=False,
    collate_fn=custom_collate
)

# load model
model = CLIP(
    embed_dim=512,
    image_resolution=224,
    vision_layers=12,
    vision_width=768,
    vision_patch_size=32,
    context_length=77,
    vocab_size=49408,
    transformer_width=512,
    transformer_heads=8,
    transformer_layers=12
).to(device)

model.load_state_dict(torch.load(model_path, map_location=device))      # load weights; state_dict = dictionary with all weighs; modell is running on CPU or GPU
model.eval()        # mode evalu: No training, no calculiation of the gradient

#create embeddings

all_features = []
all_captions = []

with torch.no_grad():                                           # no gradient, because we are not training anymore
    for batch in tqdm(dataloader, desc="Encoding images"):      # tqdm = progress bar
        if batch is None:
            continue
        images, _, ids = batch                                  # only guard images and ids, not tokens
        images = images.to(device)

        image_features = model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        all_features.append(image_features.cpu())
        all_captions.extend(ids)


        # save
        torch.save({
    "image_features": torch.cat(all_features),  # make a big tensor out of the batches; [N, 512]
    "captions": all_captions    # list of str, same order like embeddings; [N] list of strings --> Dict with ensor and captions
}, output_path)

print(f"Embeddings saved in: {output_path}")


# Output Example: 
# captions[0]
# >>> "a brown bear standing in a river"

# image_features[0][:5] (possible until 512)
# >>> tensor([ 0.1032, -0.0541, 0.2483, 0.0179, -0.1927])
