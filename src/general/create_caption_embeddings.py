import torch
import sys
import os
import pandas as pd

# CLIP-Modell importieren (Pfad ggf. anpassen)
sys.path.append("/home/proj25gr4/CLIP")
from clip.model import CLIP
from clip.simple_tokenizer import SimpleTokenizer

# Parameter
CLIP_MODEL_PATH = "/home/proj25gr4/proj25gr4/models/best.pth"
CAPTIONS_PATH = "/home/proj25gr4/proj25gr4/src/data/clip_embeddings.pth"
OUTPUT_PATH = "/home/proj25gr4/proj25gr4/src/data/clip_text_embeddings.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Lade Captions
saved = torch.load(CAPTIONS_PATH)
captions = saved['captions']  # Liste von Strings oder Sample-IDs

# if the captions are sample_IDS, get real ones from the dataFrame
if not isinstance(captions[0], str):
    df = pd.read_parquet("/home/proj25gr4/proj25gr4/src/data/cleaned_bear.parquet")
    lookup_table = {row['sample_id']: row['caption'] for _, row in df.iterrows()}
    captions = [lookup_table.get(sample_id, "UNKNOWN") for sample_id in captions]

# CLIP-Modell laden
clip_model = CLIP(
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
).to(DEVICE)
clip_checkpoint = torch.load(CLIP_MODEL_PATH, map_location=DEVICE)
clip_model.load_state_dict(clip_checkpoint)
clip_model.eval()

# Tokenizer
tokenizer = SimpleTokenizer()

# Text-Embeddings berechnen
all_text_features = []
with torch.no_grad():
    for caption in captions:
        tokens = tokenizer.encode(caption)
        tokens = tokens[:77]  # ggf. auf context_length beschränken
        tokens = tokens + [0] * (77 - len(tokens))  # Padding
        tokens_tensor = torch.tensor([tokens], dtype=torch.long).to(DEVICE)
        text_features = clip_model.encode_text(tokens_tensor)  # [1, 512]
        all_text_features.append(text_features.cpu())

all_text_features = torch.cat(all_text_features, dim=0)  # [N, 512]

# Speichern
torch.save({'text_features': all_text_features, 'captions': captions}, OUTPUT_PATH)
print(f"Saved text embeddings to {OUTPUT_PATH}")