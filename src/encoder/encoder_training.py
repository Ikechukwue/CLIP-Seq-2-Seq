import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
from torch.utils.data import DataLoader, default_collate
from src.universal_general.dataset import CustomDataset
from src.universal_general.early_stopping import EarlyStopper
import pandas as pd
import torch
import sys
import numpy as np
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", message="Palette images with Transparency expressed in bytes should be converted to RGBA images")
sys.path.append("/home/proj25gr4/CLIP")
from clip.model import CLIP
from torch.utils.tensorboard.writer import SummaryWriter
from datetime import datetime
from sklearn.model_selection import train_test_split

class EncoderTraining: 
    def __init__(self, name, batch_size=64, context_length=20, filter=True):

        self.output_dir = f"/home/proj25gr4/proj25gr4/src/models/{name}"
        self.model_path = os.path.join(self.output_dir, "best_encoder.pth")
        self.checkpoint_dir = os.path.join(self.output_dir, "checkpoints_encoder")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.dataset_train = None
        self.dataset_val = None
        self.dataset_test = None
        self.dataloader_train = None
        self.dataloader_val = None
        self.dataloader_test = None
        self.batch_size = batch_size
        self.context_length = context_length
        self.filter = filter
        

    def load_datasets(self):
        # Load and filter data
        image_dir = "/data/langer/LAION/laion/images"
        df = pd.read_parquet("/home/proj25gr4/proj25gr4/src/data/cleaned_bear.parquet")
        # Filter for bear-related captions and focus solely on bears. Not stuff like 'bearings' or 'bearish'
        if self.filter:
            df = df[df['caption'].str.contains(r"bears?\b", case=False, regex=True)]
        else:
            df = df[df['caption'].str.contains("bear", case=False)]
        # create small subset for testing TODO auskommentieren, wenn fertig!
        df = df.sample(n=2500, random_state=42)
        
        # Prepare dataset and dataloader
        df_train, df_temp = train_test_split(df, test_size=0.2, random_state=42)
        df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=42)
        
        # Create Dataset instances
        self.dataset_train = CustomDataset(df_train, image_dir, cleaned=True, augment=True)
        self.dataset_val = CustomDataset(df_val, image_dir, cleaned=True, augment=False)
        self.dataset_test = CustomDataset(df_test, image_dir, cleaned=True, augment=False)
        

        self.dataloader_train = DataLoader(
            self.dataset_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            drop_last=True,
            collate_fn=self.custom_collate
        )

        self.dataloader_val = DataLoader(
            self.dataset_val,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            drop_last=False,
            collate_fn=self.custom_collate
        )

        self.dataloader_test = DataLoader(
            self.dataset_test,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            drop_last=False,
            collate_fn=self.custom_collate
        )

    def custom_collate(self, batch):
        batch = [item for item in batch if item is not None]
        if len(batch) == 0:
            return None
        return default_collate(batch)

    def train(self, start_epoch=0, end_epoch=60, load_path=""):
        self.output_dir = self.output_dir 
        model_path = self.model_path
        checkpoint_dir = self.checkpoint_dir

        os.makedirs(checkpoint_dir, exist_ok=True)
        if self.dataset_train is None or self.dataset_val is None:
            raise ValueError("Datasets not loaded. Call load_datasets() first.")
        
        dataloader_val = self.dataloader_val
        dataloader_test = self.dataloader_test
        dataloader_train = self.dataloader_train
        batch_size = self.batch_size
        epochs = end_epoch
        context_length = self.context_length
        # initalise CLIP-Model 
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model = CLIP(
            embed_dim=512,
            image_resolution=224,
            vision_layers=12, 
            vision_width=768,
            vision_patch_size=32,
            context_length=context_length,
            vocab_size=49408,
            transformer_width=512,
            transformer_heads=8,
            transformer_layers=12
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.15)
        stopper = EarlyStopper(patience=5, threshold=0.1, mode='max')
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
        

        if os.path.exists(self.model_path):
            print(f"Load Model, Optimizer, Early Stopping and Scheduler from: {self.model_path}")
            checkpoint = torch.load(self.model_path, map_location=device)

            model.load_state_dict(checkpoint['model_state_dict'])            
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']

            if 'early_stopper_state_dict' in checkpoint:
                stopper = EarlyStopper.from_state_dict(checkpoint['early_stopper_state_dict'])
                print("EarlyStopper state loaded.")
            else:
                print("EarlyStopper state not found in checkpoint. Initializing new.")

            print(f"Model successfully loaded. Starting training from epoch {start_epoch + 1}.")
        else:
            print(f"No checkpoint found at {load_path}. Starting training from scratch.")



        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        runs_dir = "/home/proj25gr4/proj25gr4/runs_encoder"
        log_name = f"test_bs{dataloader_train.batch_size}_lr{optimizer.param_groups[0]['lr']}_{timestamp}"
        writer = SummaryWriter(log_dir=os.path.join(runs_dir, log_name))


        print("Start Training\n")
        

        mean_loss = float('inf')
        mean_cosine_sim_epoch = 0.0
        epoch_recall_i2t = 0.0
        epoch_recall_t2i = 0.0
        epoch_recall_i2t_5 = 0.0
        epoch_recall_t2i_5 = 0.0
        mean_val_loss = float('inf')
        mean_val_cosine_sim = 0.0
        val_total_correct_i2t = 0
        val_total_correct_t2i = 0
        val_total_correct_i2t_5 = 0
        val_total_correct_t2i_5 = 0
        val_total_samples = 0

        for epoch in range(start_epoch, epochs):
            model.train()
            loss_sum = 0.0
            cosine_sim_sum = 0.0

            total_correct_i2t = 0
            total_correct_t2i = 0
            total_correct_i2t_5 = 0
            total_correct_t2i_5 = 0

            total_samples = 0

            for batch_idx, batch in enumerate(tqdm(dataloader_train, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")):
                if batch is None:
                    continue
                images, tokens, ids = batch
                images = images.to(device)
                tokens = tokens.to(device)
                # to cut out unneccesary information in the captions
                tokens = tokens[:, :context_length]  # keep only first 77 tokens per caption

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
            model.eval()
            val_loss_sum = 0.0
            val_cosine_sim_sum = 0.0

            val_total_correct_i2t = 0
            val_total_correct_t2i = 0
            val_total_correct_i2t_5 = 0
            val_total_correct_t2i_5 = 0
            val_total_samples = 0

            with torch.no_grad():
                for batch in dataloader_val:
                    if batch is None:
                        continue
                    images, tokens, ids = batch
                    images = images.to(device)
                    tokens = tokens.to(device)
                    # to cut out unneccesary information in the captions
                    tokens = tokens[:, :context_length]  # keep only first 77 tokens per caption
                    image_features = model.encode_image(images)
                    text_features = model.encode_text(tokens)

                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                    logits_per_image = image_features @ text_features.t()
                    logits_per_text = logits_per_image.t()
                    labels = torch.arange(images.size(0), device=device)

                    loss_img = torch.nn.functional.cross_entropy(logits_per_image, labels)
                    loss_txt = torch.nn.functional.cross_entropy(logits_per_text, labels)
                    loss = (loss_img + loss_txt) / 2
                    val_loss_sum += loss.item()

                    cosine_sim_diag = torch.diag(logits_per_image)
                    val_cosine_sim_sum += cosine_sim_diag.mean().item()

                    preds_i2t = torch.argmax(logits_per_image, dim=1)
                    preds_t2i = torch.argmax(logits_per_text, dim=1)

                    top5_preds_i2t = torch.topk(logits_per_image, k=5, dim=1).indices
                    top5_preds_t2i = torch.topk(logits_per_text, k=5, dim=1).indices

                    val_total_correct_i2t_5 += (top5_preds_i2t == labels.unsqueeze(1)).any(dim=1).sum().item()
                    val_total_correct_t2i_5 += (top5_preds_t2i == labels.unsqueeze(1)).any(dim=1).sum().item()

                    val_total_correct_i2t += (preds_i2t == labels).sum().item()
                    val_total_correct_t2i += (preds_t2i == labels).sum().item()
                    val_total_samples += images.size(0)

            mean_val_loss = val_loss_sum / len(dataloader_val)
            mean_val_cosine_sim = val_cosine_sim_sum / len(dataloader_val)

            mean_cosine_sim_epoch = cosine_sim_sum / len(dataloader_train)
            mean_loss = loss_sum / len(dataloader_train)
            epoch_recall_i2t = total_correct_i2t / total_samples
            epoch_recall_t2i = total_correct_t2i / total_samples
            epoch_recall_i2t_5 = total_correct_i2t_5 / total_samples
            epoch_recall_t2i_5 = total_correct_t2i_5 / total_samples


            print(f"Epoch {epoch+1}/{epochs} - Cosine Similarity: {mean_cosine_sim_epoch:.4f} - Loss: {mean_loss:.4f}")
            print(f"Recall@1 I→T: {epoch_recall_i2t*100:.2f}% | T→I: {epoch_recall_t2i*100:.2f}%\n")
            print(f"Recall@5 I→T: {epoch_recall_i2t_5*100:.2f}% | T→I: {epoch_recall_t2i_5*100:.2f}%\n")
            print(f"Validation Loss: {mean_val_loss:.4f} - Validation Cosine Similarity: {mean_val_cosine_sim:.4f}")
            print(f"Validation Recall@1 I→T: {val_total_correct_i2t / val_total_samples * 100:.2f}% | T→I: {val_total_correct_t2i / val_total_samples * 100:.2f}%\n")
            print(f"Validation Recall@5 I→T: {val_total_correct_i2t_5 / val_total_samples * 100:.2f}% | T→I: {val_total_correct_t2i_5 / val_total_samples * 100:.2f}%\n")
            # Tensorboard Parameters
            writer.add_scalar("Loss/train", mean_loss, epoch)   
            writer.add_scalar("CosineSimilarity/train", mean_cosine_sim_epoch, epoch)
            writer.add_scalar("Recall@1/Image→Text", epoch_recall_i2t, epoch)
            writer.add_scalar("Recall@1/Text→Image", epoch_recall_t2i, epoch)
            writer.add_scalar("Loss/val", mean_val_loss, epoch)
            writer.add_scalar("CosineSimilarity/val", mean_val_cosine_sim, epoch)
            writer.add_scalar("Recall@1/val_Image→Text", val_total_correct_i2t / val_total_samples, epoch)
            writer.add_scalar("Recall@1/val_Text→Image", val_total_correct_t2i / val_total_samples, epoch)
            writer.add_scalar("Recall@5/val_Image→Text", val_total_correct_i2t_5 / val_total_samples, epoch)
            writer.add_scalar("Recall@5/val_Text→Image", val_total_correct_t2i_5 / val_total_samples, epoch)
            # Recall @5 paramaters
            writer.add_scalar("Training: Recall@5/I→T", epoch_recall_i2t_5, epoch)
            writer.add_scalar("Training: Recall@5/T→I", epoch_recall_t2i_5, epoch)
            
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
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': lr_scheduler.state_dict(),
                    'epoch': epoch + 1,
                    'early_stopper_state_dict': stopper.state_dict()
                }, model_path)
                writer.add_scalar("BestEpoch/Marker", 1.0, epoch)
                print(f"New best encoder model with optimizer & scheduler saved at epoch {epoch+1}")




                # early stopping?
            if stopper.early_stop:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

            # Save model checkpoint
            if (epoch + 1) % 5 == 0:  # alle 5 Epochen
                ckpt_path = os.path.join(checkpoint_dir, f"encoder_epoch{epoch+1:04}.pth")
                torch.save(model.state_dict(), ckpt_path)
                print(f"Checkpoint saved: {ckpt_path}")

        print("\nTraining abgeschlossen!")

        # --- TEST RUN ---
        model.eval()
        test_loss_sum = 0.0
        test_cosine_sim_sum = 0.0

        test_total_correct_i2t = 0
        test_total_correct_t2i = 0
        test_total_correct_i2t_5 = 0
        test_total_correct_t2i_5 = 0
        test_total_samples = 0

        with torch.no_grad():
            for batch in dataloader_test:
                if batch is None:
                    continue
                images, tokens, ids = batch
                images = images.to(device)
                tokens = tokens.to(device)
                tokens = tokens[:, :context_length]

                image_features = model.encode_image(images)
                text_features = model.encode_text(tokens)

                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                logits_per_image = image_features @ text_features.t()
                logits_per_text = logits_per_image.t()
                labels = torch.arange(images.size(0), device=device)

                loss_img = torch.nn.functional.cross_entropy(logits_per_image, labels)
                loss_txt = torch.nn.functional.cross_entropy(logits_per_text, labels)
                loss = (loss_img + loss_txt) / 2
                test_loss_sum += loss.item()

                cosine_sim_diag = torch.diag(logits_per_image)
                test_cosine_sim_sum += cosine_sim_diag.mean().item()

                preds_i2t = torch.argmax(logits_per_image, dim=1)
                preds_t2i = torch.argmax(logits_per_text, dim=1)

                top5_preds_i2t = torch.topk(logits_per_image, k=5, dim=1).indices
                top5_preds_t2i = torch.topk(logits_per_text, k=5, dim=1).indices

                test_total_correct_i2t_5 += (top5_preds_i2t == labels.unsqueeze(1)).any(dim=1).sum().item()
                test_total_correct_t2i_5 += (top5_preds_t2i == labels.unsqueeze(1)).any(dim=1).sum().item()

                test_total_correct_i2t += (preds_i2t == labels).sum().item()
                test_total_correct_t2i += (preds_t2i == labels).sum().item()
                test_total_samples += images.size(0)

        mean_test_loss = test_loss_sum / len(dataloader_test)
        mean_test_cosine_sim = test_cosine_sim_sum / len(dataloader_test)
        test_recall_i2t = test_total_correct_i2t / test_total_samples
        test_recall_t2i = test_total_correct_t2i / test_total_samples
        test_recall_i2t_5 = test_total_correct_i2t_5 / test_total_samples
        test_recall_t2i_5 = test_total_correct_t2i_5 / test_total_samples

        print(f"Test Loss: {mean_test_loss:.4f} - Test Cosine Similarity: {mean_test_cosine_sim:.4f}")
        print(f"Test Recall@1 I→T: {test_recall_i2t*100:.2f}% | T→I: {test_recall_t2i*100:.2f}%")
        print(f"Test Recall@5 I→T: {test_recall_i2t_5*100:.2f}% | T→I: {test_recall_t2i_5*100:.2f}%")

        # Log test metrics to TensorBoard
        writer.add_scalar("Loss/test", mean_test_loss)
        writer.add_scalar("CosineSimilarity/test", mean_test_cosine_sim)
        writer.add_scalar("Recall@1/test_Image→Text", test_recall_i2t)
        writer.add_scalar("Recall@1/test_Text→Image", test_recall_t2i)
        writer.add_scalar("Recall@5/test_Image→Text", test_recall_i2t_5)
        writer.add_scalar("Recall@5/test_Text→Image", test_recall_t2i_5)



        # Tensorboard Parameters
        writer.add_hparams(
            {
                'epochs': epochs,
                'batch_size': dataloader_train.batch_size,
                'dataset_size': len(self.dataset_train),
            },
            {
                'training_loss': mean_loss,
                'training_recall@1_i2t': epoch_recall_i2t,
                'training_recall@1_t2i': epoch_recall_t2i,
                'training_recall@5_i2t': epoch_recall_i2t_5,
                'training_recall@5_t2i': epoch_recall_t2i_5,
                'training_cosine_sim': mean_cosine_sim_epoch,
                'val_loss': mean_val_loss,
                'val_recall@1_i2t': val_total_correct_i2t / val_total_samples,
                'val_recall@1_t2i': val_total_correct_t2i / val_total_samples,
                'val_recall@5_i2t': val_total_correct_i2t_5 / val_total_samples,
                'val_recall@5_t2i': val_total_correct_t2i_5 / val_total_samples,
                'val_cosine_sim': mean_val_cosine_sim,
                'test_loss': mean_test_loss,
                'test_recall@1_i2t': test_recall_i2t,
                'test_recall@1_t2i': test_recall_t2i,
                'test_recall@5_i2t': test_recall_i2t_5,
                'test_recall@5_t2i': test_recall_t2i_5,
                'test_cosine_sim': mean_test_cosine_sim

            }
        )

        writer.close()

# start Tensorboard; Terminal: tensorboard --logdir=/home/proj25gr4/proj25gr4/runs_encoder