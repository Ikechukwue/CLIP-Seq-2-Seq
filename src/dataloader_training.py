from torch.utils.data import DataLoader, default_collate
from dataset import CustomDataset
import pandas as pd
import torch
import sys
import numpy as np
#if not hasattr(np, 'bool8'):
#    np.bool8 = np.bool_
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", message="Palette images with Transparency expressed in bytes should be converted to RGBA images")
sys.path.append("/home/proj25gr4/CLIP")
from clip.model import CLIP
from torch.utils.tensorboard.writer import SummaryWriter
from early_stopping import EarlyStopper
from datetime import datetime
import os

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(os.path.join(base_dir, "models"), exist_ok=True)
model_path = os.path.join(base_dir, "models", "best.pth")



# Load and filter data
df = pd.read_parquet("/data/langer/LAION/laion/bear.parquet")
df = df[df['caption'].str.contains("bear", case=False)]

# create small subset for testing TODO auskommentieren, wenn fertig!
# df = df.sample(n=250, random_state=42)

# Prepare dataset and dataloader
dataset = CustomDataset(df, "/data/langer/LAION/laion/images")

def custom_collate(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)

dataloader = DataLoader(
    dataset,
    batch_size=128, #TODO meeeehr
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

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.2)
stopper = EarlyStopper(patience=5, threshold=0.1, mode='max')
lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
runs_dir = "/home/proj25gr4/proj25gr4/runs"
log_name = f"test_bs{dataloader.batch_size}_lr{optimizer.param_groups[0]['lr']}_{timestamp}"
writer = SummaryWriter(log_dir=os.path.join(runs_dir, log_name))


print("Start Training\n")
epochs = 1

mean_loss = float('nan')
mean_cosine_sim_epoch = float('nan')
epoch_recall_i2t = float('nan')
epoch_recall_t2i = float('nan')
epoch_recall_i2t_5 = float('nan')
epoch_recall_t2i_5 = float('nan')

for epoch in range(epochs):
    model.train()
    loss_sum = 0.0
    cosine_sim_sum = 0.0

    total_correct_i2t = 0
    total_correct_t2i = 0
    total_correct_i2t_5 = 0
    total_correct_t2i_5 = 0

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
        cosine_sim_diag = torch.diag(logits_per_image)
        mean_cosine_sim = cosine_sim_diag.mean().item()
        cosine_sim_sum += mean_cosine_sim
        logits_per_text = logits_per_image.t()


        # Contrastive loss
        labels = torch.arange(images.size(0), device=device)
        loss_img = torch.nn.functional.cross_entropy(logits_per_image, labels)
        loss_txt = torch.nn.functional.cross_entropy(logits_per_text, labels)
        loss = (loss_img + loss_txt) / 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr_scheduler.step(mean_cosine_sim)

        loss_sum += loss.item()

        # Accuracy/Recall@1 calculation
        with torch.no_grad():
            # Recall@1
            preds_i2t = torch.argmax(logits_per_image, dim=1)
            preds_t2i = torch.argmax(logits_per_text, dim=1)
            # Recall@5
            # Image --> Text
            top5_preds_i2t = torch.topk(logits_per_image, k=5, dim=1).indices
            top5_correct_i2t = (top5_preds_i2t == labels.unsqueeze(1)).any(dim=1).sum().item() # unsqueeze: create row
            # Text --> Image
            top5_preds_t2i = torch.topk(logits_per_text, k=5, dim=1).indices
            top5_correct_t2i = (top5_preds_t2i == labels.unsqueeze(1)).any(dim=1).sum().item()
            
            # Count Recall@5
            total_correct_i2t_5 += top5_correct_i2t
            total_correct_t2i_5 += top5_correct_t2i

            # Count Recall@1
            total_correct_i2t += (preds_i2t == labels).sum().item()
            total_correct_t2i += (preds_t2i == labels).sum().item()
            total_samples += images.size(0)


    mean_cosine_sim_epoch = cosine_sim_sum / len(dataloader)
    mean_loss = loss_sum / len(dataloader)
    epoch_recall_i2t = total_correct_i2t / total_samples
    epoch_recall_t2i = total_correct_t2i / total_samples
    epoch_recall_i2t_5 = total_correct_i2t_5 / total_samples
    epoch_recall_t2i_5 = total_correct_t2i_5 / total_samples


    print(f"Epoch {epoch+1}/{epochs} - Cosine Similarity: {mean_cosine_sim_epoch:.4f} - Loss: {mean_loss:.4f}")
    print(f"Recall@1 I→T: {epoch_recall_i2t*100:.2f}% | T→I: {epoch_recall_t2i*100:.2f}%\n")
    print(f"Recall@5 I→T: {epoch_recall_i2t_5*100:.2f}% | T→I: {epoch_recall_t2i_5*100:.2f}%\n")
    
    # Tensorboard Parameters
    writer.add_scalar("Loss/train", mean_loss, epoch)   
    writer.add_scalar("CosineSimilarity/train", mean_cosine_sim_epoch, epoch)
    writer.add_scalar("Recall@1/Image→Text", epoch_recall_i2t, epoch)
    writer.add_scalar("Recall@1/Text→Image", epoch_recall_t2i, epoch)
    # Recall @5 paramaters
    writer.add_scalar("Recall@5/I→T", epoch_recall_i2t_5, epoch)
    writer.add_scalar("Recall@5/T→I", epoch_recall_t2i_5, epoch)
    # Caption Generation parameters
    #writer.add_scalar("BLEU/validation", bleu_score, epoch)


    lr = str(optimizer.param_groups[0]['lr']).replace('.', 'p')

    #if (epoch + 1) % 5 == 0:    # starting at epoch 5
    #    torch.save(
    #        model.state_dict(),
    #        f"./models/clip_bs{dataloader.batch_size}_lr{lr}_epoch{epoch+1}.pth"
    #    )# batchsize, learning rate of optimizer, epoch number, p(oint) instead of .

    # update early stopper
    stopper.step(mean_cosine_sim_epoch)

    # save model checkpoint if loss is lower than previous best
    if stopper.is_best():
        torch.save(model.state_dict(), model_path)
        writer.add_scalar("BestEpoch/Marker", 1.0, epoch)
        print(f"New best model saved at epoch {epoch+1}")



        # early stopping?
    if stopper.early_stop:
        print(f"Early stopping triggered at epoch {epoch+1}")
        break

print("\nTraining abgeschlossen!")


# Tensorboard Parameters
writer.add_hparams(
    {
        'epochs': epochs,
        'batch_size': dataloader.batch_size,
        'dataset_size': len(dataset),
    },
    {
        'final_loss': float(mean_loss),
        'final_recall@1_i2t': float(epoch_recall_i2t),
        'final_recall@1_t2i': float(epoch_recall_t2i),
        'final_recall@5_i2t': float(epoch_recall_i2t_5),
        'final_recall@5_t2i': float(epoch_recall_t2i_5),
        'final_cosine_sim': float(mean_cosine_sim_epoch)
    }
)

writer.close()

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

# Save Embedding (when we have a good model)
#    torch.save({
#    "image_features": image_features.cpu(),  # Tensor[N, D]
#    "captions": raw_captions  # Liste von Strings
#}, "data/caption_data.pt")



# TODO embeddings speichern??
# start Tensorboard; Terminal: tensorboard --logdir=runs