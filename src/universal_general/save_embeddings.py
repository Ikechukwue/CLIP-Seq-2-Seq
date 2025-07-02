import os
import torch
import argparse
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader, default_collate
import warnings
warnings.filterwarnings("ignore", message="Palette images with Transparency expressed in bytes should be converted to RGBA images")
from proj25gr4.src.universal_general.dataset import CustomDataset
from clip.model import CLIP


def custom_collate(batch):
    batch = [item for item in batch if item is not None]
    return default_collate(batch) if batch else None


def load_model(model_path, device):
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

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def create_dataloader(parquet_path, image_dir):
    df = pd.read_parquet(parquet_path)
    df = df[df['caption'].str.contains("bear", case=False)]
    dataset = CustomDataset(df, image_dir, cleaned=True)

    return DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        drop_last=False,
        collate_fn=custom_collate
    )


def generate_embeddings(model, dataloader, device):
    all_features = []
    all_captions = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding images"):
            if batch is None:
                continue
            images, _, ids = batch
            images = images.to(device)

            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            all_features.append(image_features.cpu())
            all_captions.extend(ids)

    return torch.cat(all_features), all_captions


def save_embeddings(features, captions, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save({
        "image_features": features,
        "captions": captions
    }, output_path)
    print(f"Embeddings saved to: {output_path}")
    print(f"Features shape: {features.shape}, Captions count: {len(captions)}")


def main():

    test = True # I did this just to test things out with different trained models
    if test is True:
        model_path = "/home/proj25gr4/proj25gr4/src/test/best.pth"
        output_path = "/home/proj25gr4/proj25gr4/src/test/clip_embeddings.pth"
    else:
        model_path = "/home/proj25gr4/proj25gr4/models/best.pth"
        output_path = "/home/proj25gr4/proj25gr4/src/data/clip_embeddings.pth"
    parquet_path = "/home/proj25gr4/proj25gr4/src/data/cleaned_bear.parquet"
    image_dir = "/data/langer/LAION/laion/images"
    
    

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(model_path, device)
    dataloader = create_dataloader(parquet_path, image_dir)
    features, captions = generate_embeddings(model, dataloader, device)
    save_embeddings(features, captions, output_path)


if __name__ == "__main__":
    main()
