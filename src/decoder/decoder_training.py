import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import sys
sys.path.append("/home/proj25gr4/CLIP")
from clip.model import CLIP
from clip.simple_tokenizer import SimpleTokenizer
import os
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")
import pandas as pd
from sklearn.model_selection import train_test_split
sys.path.append("/home/proj25gr4/proj25gr4/src")
from universal_general.early_stopping import EarlyStopper
from decoder.decoder_layer import DecoderLayer
from decoder.label_smoothing import LabelSmoothingLoss
from decoder.caption_decoder import CaptionDecoder
from decoder.decoder_dataset import DecoderDataset, decoder_collate
from torch.utils.tensorboard.writer import SummaryWriter
import evaluate
from tqdm import tqdm


folder = "training_enc_0820_24h_64batch"
# Load data
data_path = f"/home/proj25gr4/proj25gr4/src/models/{folder}/clip_embeddings.pth"
saved = torch.load(data_path)
image_features = saved['image_features']
captions = saved['captions']

# FOR TESTING: Load text embeddings 
#text_emb_path = "/home/proj25gr4/proj25gr4/src/data/clip_text_embeddings.pth"
#text_emb_saved = torch.load(text_emb_path)
#text_features = text_emb_saved['text_features'] 


# paths
CLIP_MODEL_PATH = f"/home/proj25gr4/proj25gr4/src/models/{folder}/best_encoder.pth"
DECODER_BEST_MODEL_PATH = f"/home/proj25gr4/proj25gr4/src/models/{folder}/decoder_model_best_mask.pth"
CHECKPOINT_DIR = "/home/proj25gr4/proj25gr4/src/models/decoder_checkpoints"

# Load cleaned dataframe
df = pd.read_parquet("/home/proj25gr4/proj25gr4/src/data/cleaned_bear.parquet")
lookup_table = {row['sample_id']: row['caption'] for _, row in df.iterrows()}

# Parameters
context_length = 77
vocab_size = 49408
embedding_dim = 512
num_epochs = 30
batch_size = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
best_bleu = 0.0


# Split data into training and validation sets
# First split: Train vs Temp (Val + Test)
image_train, image_temp, captions_train, captions_temp = train_test_split(
    image_features, captions, test_size=0.1, random_state=42
)
# Second split: Val vs Test
image_val, image_test, captions_val, captions_test = train_test_split(
    image_temp, captions_temp, test_size=0.5, random_state=42
)

# Dataset and DataLoader
train_dataset = DecoderDataset(image_train, captions_train, lookup_table, context_length)
val_dataset   = DecoderDataset(image_val, captions_val, lookup_table, context_length)
test_dataset  = DecoderDataset(image_test, captions_test, lookup_table, context_length)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=decoder_collate)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=decoder_collate)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=decoder_collate)

# Build decoder model
decoder_layer = DecoderLayer(
    d_model=embedding_dim,
    self_attn=nn.MultiheadAttention(
        embed_dim=embedding_dim, num_heads=8, batch_first=True),
    src_attn=nn.MultiheadAttention(
        embed_dim=embedding_dim, num_heads=8, batch_first=True),
    feed_forward=nn.Sequential(
        nn.Linear(embedding_dim, 2048),
        nn.ReLU(),
        nn.Linear(2048, embedding_dim)
    )
)
decoder = CaptionDecoder(layer=decoder_layer, n_layers=6).to(device)


# Initialize token embedding with pretrained CLIP embeddings
tokenizer = SimpleTokenizer()
# embeddings for the tokens
# padding_idx=0 ensures that the padding token is ignored during training
token_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0).to(device)

# Initialize token embedding with CLIP's text encoder embeddings
clip_model = None
try:
    clip_model = CLIP(
        embed_dim=512,
        image_resolution=224,
        vision_layers=12,
        vision_width=768,
        vision_patch_size=32,
        context_length=36,
        vocab_size=49408,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12
    )
    clip_checkpoint = torch.load(CLIP_MODEL_PATH, map_location="cpu")
    clip_model.load_state_dict(clip_checkpoint, strict=False)
    clip_model = clip_model.to(device)

    # Copy CLIP's token embeddings
    token_embedding = token_embedding.to(device)
    with torch.no_grad():
        if token_embedding.weight.shape == clip_model.token_embedding.weight.shape:
            token_embedding.weight.copy_(clip_model.token_embedding.weight)
            print("Initialized token embeddings with CLIP weights")
        else:
            print("Shape mismatch:",
                  token_embedding.weight.shape,
                  "vs",
                  clip_model.token_embedding.weight.shape)
            print("Using random init for token embeddings")

except Exception as e:
    print("Could not load CLIP weights, using random initialization")
    print(e)



output_projection = nn.Linear(embedding_dim, vocab_size).to(device)

# load best decoder model if it exists
if os.path.exists(DECODER_BEST_MODEL_PATH):
    checkpoint = torch.load(DECODER_BEST_MODEL_PATH, map_location=device)
    best_bleu = checkpoint.get("bleu_score", 0.0)
    decoder.load_state_dict(checkpoint["decoder_state_dict"])
    token_embedding.load_state_dict(checkpoint["token_embedding_state_dict"])
    output_projection.load_state_dict(checkpoint["output_projection_state_dict"])
    print("Loaded decoder model weights from previous best model.")
    print(f"Loaded best BLEU score from previous model: {best_bleu:.4f}") 

# Initialize output projection with CLIP's text projection (transposed)
if clip_model is not None:
    try:
        with torch.no_grad():
            output_projection.weight.copy_(clip_model.token_embedding.weight)

        print("Initialized output projection with CLIP weights")
    except:
        print("Using random initialization for output projection")
else:
    print("CLIP model not loaded, using random initialization for output projection")

# Optimizer and Label Smoothing Loss
loss_fn = LabelSmoothingLoss(num_classes=vocab_size, smoothing=0.1, ignore_index=0)
optimizer = torch.optim.AdamW(
    list(decoder.parameters()) +
    list(token_embedding.parameters()) +
    list(output_projection.parameters()),
    lr=1e-4,
    weight_decay=0.01  # Add weight decay for regularization
)

# Add learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)

# Add early stopping
early_stopper = EarlyStopper(patience=10, mode='max', threshold=0.01) 

# Tensorboard Parameters
runs_dir = "/home/proj25gr4/proj25gr4/runs_decoder"
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
log_name = f"decoder_bs{batch_size}_lr{optimizer.param_groups[0]['lr']}_{timestamp}"
writer = SummaryWriter(log_dir=os.path.join(runs_dir, log_name))


def generate_causal_mask(seq_len: int, device: torch.device):
    """Create a causal attention mask for autoregressive decoding."""
    mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1)
    return mask.to(device)

# Bilingual Evaluation Understudy: how similar the generated captions are to the real captions 
def compute_bleu(pred_text, target_text):
    """
    Simple unigram BLEU score: proportion of predicted tokens that appear in the target.
    """
    # Split both predicted and target text into word tokens
    pred_tokens = pred_text.split()
    target_tokens = target_text.split()

    if not pred_tokens or not target_tokens:
        return 0.0

    # Count how many predicted tokens also appear in the target
    # simple "overlap" count (no position or frequency matching)
    overlap = sum(1 for token in pred_tokens if token in target_tokens)
    # Precision: what fraction of predicted tokens were "correct", appeared in the target
    precision = overlap / len(pred_tokens)
    return precision

def evaluate_model(decoder, token_embedding, output_projection, val_loader, loss_fn, tokenizer, writer=None, epoch=None):
    decoder.eval()
    total_loss = 0
    total_bleu = 0
    bleu_metric = evaluate.load("bleu")
    total_correct = 0
    total_tokens = 0
    total_length = 0
    num_batches = 0

    # Tokenlists for BLEU score calculation
    all_predictions = []
    all_references = []

    sos_token = tokenizer.encoder["<|startoftext|>"]
    eos_token = tokenizer.encoder["<|endoftext|>"]

    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue

            

            image_features = batch['image_features'].unsqueeze(1).to(device)
            input_tokens = batch['input_tokens'].to(device)
            target_tokens = batch['target_tokens'].to(device)

            input_embeddings = token_embedding(input_tokens)
            causal_mask = generate_causal_mask(input_tokens.size(1), device)

            decoded_output = decoder(
                x=input_embeddings,
                memory=image_features,
                src_mask=None,
                tgt_mask=causal_mask
            )

            logits = output_projection(decoded_output)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), target_tokens.reshape(-1))
            total_loss += loss.item()

            predictions = torch.argmax(logits, dim=-1)

            for i in range(predictions.size(0)):
                pred_tokens = [t for t in predictions[i].tolist() if t not in [0, sos_token, eos_token]]
                tgt_tokens = [t for t in target_tokens[i].tolist() if t not in [0, sos_token, eos_token]]
                total_length += len(pred_tokens)

                # BLEU score calculation, how good the generated captions are compared to the real captions
                # Decode predicted and target token sequences into text
                pred_text = tokenizer.decode(pred_tokens)   
                tgt_text = tokenizer.decode(tgt_tokens)

                all_predictions.append(pred_text)
                all_references.append([tgt_text])

            # Token-wise accuracy
            # Flatten the predictions and targets for token-level comparison
            flat_predictions = predictions.reshape(-1)
            flat_targets = target_tokens.reshape(-1)

            # Create a mask to exclude padding tokens (index 0)
            non_pad_mask = (flat_targets != 0)

            # Compare prediction and target at each position (ignoring padding)
            is_correct = (flat_predictions == flat_targets)  # True where prediction is correct
            is_not_padding = (flat_targets != 0)             # True where it's not a padding token

            # Count how many correct predictions are not padding
            correct_predictions_batch = (is_correct & is_not_padding).sum().item()

            # Count how many real (non-padding) tokens there are
            num_non_pad_tokens_batch = is_not_padding.sum().item()


            # Accumulate totals across all batches
            total_correct += correct_predictions_batch
            total_tokens += num_non_pad_tokens_batch

            num_batches += 1

# calculate average metrics per epoch
    avg_loss = total_loss / num_batches if num_batches else float('inf')
    #avg_bleu = total_bleu / num_batches if num_batches else 0.0
    #bleu_result = bleu_metric.compute(predictions=all_predictions, references=all_references)
    
    # Dann BLEU berechnen:
    filtered_predictions = []
    filtered_references = []
    for pred, ref in zip(all_predictions, all_references):
        if pred and pred.strip() and ref and ref[0] and ref[0].strip():
            filtered_predictions.append(pred)
            filtered_references.append(ref)

    if len(filtered_predictions) == 0:
        avg_bleu = 0.0
    else:
        bleu_result = bleu_metric.compute(predictions=filtered_predictions, references=filtered_references)
        if bleu_result is not None and "bleu" in bleu_result:
            avg_bleu = bleu_result["bleu"] 
        else:
            avg_bleu = 0.0
            print("Bleu calculation failed, setting avg_bleu to 0.0")

    
    avg_accuracy = total_correct / total_tokens if total_tokens else 0.0
    avg_length = total_length / (len(val_loader.dataset) or 1)

    # Tensorboard logging
    if writer and epoch is not None:
        writer.add_scalar("Metrics/BLEU", avg_bleu, epoch)
        writer.add_scalar("Metrics/Accuracy", avg_accuracy, epoch)
        writer.add_scalar("Metrics/AvgCaptionLength", avg_length, epoch)

    return avg_loss, avg_bleu, avg_accuracy, avg_length

# Train the decoder
def train_decoder(decoder, dataloader, optimizer, scheduler, device, best_bleu=0.0, num_epochs=10):
    print("Start Training\n")
    decoder.train()

    avg_loss = float('inf')
    val_loss = float('inf')
    val_len = 0.0
    val_acc = 0.0
    
    for epoch in range(num_epochs):
        decoder.train()
        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch")):
            if batch is None:
                continue
            
            # Prepare Input data
            image_features = batch['image_features'].unsqueeze(1).to(device)  # [B, 1, 512]
            input_tokens = batch['input_tokens'].to(device)  # [B, T-1]
            target_tokens = batch['target_tokens'].to(device)  # [B, T-1]

            optimizer.zero_grad()

            # Token embeddings
            input_embeddings = token_embedding(input_tokens)  # [B, T-1, 512]

            # Generate causal mask
            tgt_seq_len = input_tokens.size(1)
            causal_mask = generate_causal_mask(tgt_seq_len, device)

            # Forward pass
            decoded_output = decoder(
                x=input_embeddings,
                memory=image_features,
                src_mask=None,
                tgt_mask=causal_mask
            )

            # Output projection to [B, T-1, vocab_size]
            logits = output_projection(decoded_output)

            # Compute loss
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), target_tokens.reshape(-1))
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                list(decoder.parameters()) + 
                list(token_embedding.parameters()) + 
                list(output_projection.parameters()), 
                max_norm=1.0
            )
            
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        # Could implement early stopping based on validation loss here
        scheduler.step()
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        current_lr = scheduler.get_last_lr()[0]

        val_loss, val_bleu, val_acc, val_len = evaluate_model(
                            decoder,
                            token_embedding,
                            output_projection,
                            val_loader,
                            loss_fn,
                            tokenizer=tokenizer,
                            writer=writer,
                            epoch=epoch
                            )

        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, BLEU: {val_bleu:.4f}, Acc: {val_acc:.4f}, Len: {val_len:.4f}")

        # TensorBoard Logging
        writer.add_scalar("Loss/train", avg_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("LR", current_lr, epoch)
        writer.add_scalar("Metrics/Accuracy", val_acc, epoch)
        writer.add_scalar("Metrics/AvgCaptionLength", val_len, epoch)

        # Early stopping
        early_stopper.step(val_bleu)

        # save model if bleu score improves
        if early_stopper.is_best():
            best_bleu = val_bleu
            save_final_model(decoder, token_embedding, output_projection, suffix="best_mask", bleu_score_to_save=best_bleu)
            print(f"New best decoder model saved at epoch {epoch+1} with BLEU: {val_bleu:.4f}")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            save_checkpoint(decoder, token_embedding, output_projection, epoch + 1, avg_loss, best_bleu)

        if early_stopper.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
       
    

    
    # Final evaluation on test set
    test_loss, test_bleu, test_acc, test_len = evaluate_model(
        decoder, token_embedding, output_projection, test_loader, loss_fn, tokenizer=tokenizer
        )

    print(f"Test Loss: {test_loss:.4f}")

    # Save final model
    save_final_model(decoder, token_embedding, output_projection, bleu_score_to_save=best_bleu)
    # Hyperparameter Summary TensorBoard
    writer.add_hparams(
    {
        'epochs': num_epochs,
        'batch_size': batch_size,
        'dataset_size': len(train_dataset),
        'learning_rate': optimizer.param_groups[0]['lr'],
        'weight_decay': optimizer.param_groups[0]['weight_decay'],
        'embedding_dim': embedding_dim,
        'num_decoder_layers': len(decoder.layers)
    },
    {
        'final_train_loss': avg_loss,
        'final_val_loss': val_loss,
        'best_val_bleu': best_bleu,
        'final_val_acc': val_acc,
        'final_val_len': val_len,
        'final_test_loss': test_loss,
        'final_test_bleu': test_bleu,
        'final_test_acc': test_acc,
        'final_test_len': test_len
    }
)
    writer.close()

def save_checkpoint(decoder, token_embedding, output_projection, epoch, loss, best_bleu):
    checkpoint_dir = "/home/proj25gr4/proj25gr4/src/models/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    torch.save({
        "epoch": epoch,
        "loss": loss,
        "decoder_state_dict": decoder.state_dict(),
        "token_embedding_state_dict": token_embedding.state_dict(),
        "output_projection_state_dict": output_projection.state_dict(),
        "best_bleu": best_bleu
    }, os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pth"))

def save_final_model(decoder, token_embedding, output_projection, suffix="final_mask", bleu_score_to_save=None):
    model_save_dir = f"/home/proj25gr4/proj25gr4/src/models/{folder}"
    os.makedirs(model_save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"decoder_model_{suffix}.pth"
    save_path = os.path.join(model_save_dir, filename)
    
    checkpoint = {
        "decoder_state_dict": decoder.state_dict(),
        "token_embedding_state_dict": token_embedding.state_dict(),
        "output_projection_state_dict": output_projection.state_dict(),
    }
    if bleu_score_to_save is not None:
        checkpoint["bleu_score"] = bleu_score_to_save

    torch.save(checkpoint, save_path)
    print(f"Final decoder model saved at: {save_path}")

# needed for beam caption generation
# This function implements beam search for generating captions.
# It maintains multiple sequences (beams) and expands them iteratively,
def beam_search(decoder, context, beam_size=3, max_length=20, sos_token=1, eos_token=2):
    device = context.device
    beams = [(torch.tensor([sos_token], device=device), 0.0)]  # (sequence, log_prob)
    completed = []

    for _ in range(max_length):
        new_beams = []
        for seq, score in beams:
            if seq[-1].item() == eos_token:
                completed.append((seq, score))
                continue

            logits = decoder(seq.unsqueeze(0), context)  # (1, seq_len, vocab)
            logits = logits[:, -1, :]  # (1, vocab)
            log_probs = F.log_softmax(logits, dim=-1)

            topk_log_probs, topk_tokens = log_probs.topk(beam_size)
            for log_prob, token in zip(topk_log_probs[0], topk_tokens[0]):
                new_seq = torch.cat([seq, token.unsqueeze(0)])
                new_beams.append((new_seq, score + log_prob.item()))

        # Keep only top `beam_size` sequences
        new_beams.sort(key=lambda x: x[1], reverse=True)
        beams = new_beams[:beam_size]

    completed += beams
    completed.sort(key=lambda x: x[1], reverse=True)
    return completed[0][0]  # return best sequence

def generate_caption(image_feature, decoder, token_embedding, output_projection, tokenizer, max_length=50, temperature=0.7):
    decoder.eval()
    token_embedding.eval()
    output_projection.eval()

    with torch.no_grad():
        image_feature = image_feature.unsqueeze(0).unsqueeze(1).to(device)  # [1, 1, 512]

        sos_token = tokenizer.encoder["<|startoftext|>"]
        eos_token = tokenizer.encoder["<|endoftext|>"]

        input_tokens = torch.tensor([[sos_token]], dtype=torch.long).to(device)

        for step in range(max_length):
            input_embeddings = token_embedding(input_tokens)
            seq_len = input_tokens.size(1)
            tgt_mask = generate_causal_mask(seq_len, device)

            decoded = decoder(
                x=input_embeddings,
                memory=image_feature,
                src_mask=None,
                tgt_mask=tgt_mask
            )

            logits = output_projection(decoded[:, -1, :])

            if temperature > 0:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            input_tokens = torch.cat([input_tokens, next_token], dim=1)

            if next_token.squeeze().item() == eos_token:
                break

        token_ids = input_tokens.squeeze().tolist()
        if token_ids[0] == sos_token:
            token_ids = token_ids[1:]
        if eos_token in token_ids:
            token_ids = token_ids[:token_ids.index(eos_token)]

        # Only remove <pad> if tokenizer uses 0 as pad
        token_ids = [token for token in token_ids if token != 0]

        caption = tokenizer.decode(token_ids)
        return caption
    
#This function generates a caption for an image using beam search.
# It uses a beam search strategy to explore multiple possible sequences of tokens,
# keeping track of the best sequences based on their log probabilities.
# The function returns the best caption generated by the model.
def generate_caption_beam(image_feature, decoder, token_embedding, output_projection, tokenizer, 
                          max_length=50, beam_size=3):
    decoder.eval()
    token_embedding.eval()
    output_projection.eval()

    with torch.no_grad():
        image_feature = image_feature.unsqueeze(0).unsqueeze(1).to(device)

        sos_token = tokenizer.encoder["<|startoftext|>"]
        eos_token = tokenizer.encoder["<|endoftext|>"]

        beams = [ (torch.tensor([[sos_token]], dtype=torch.long, device=device), 0.0) ]
        completed = []

        for _ in range(max_length):
            new_beams = []
            for input_tokens, score in beams:
                if input_tokens[0, -1].item() == eos_token:
                    completed.append((input_tokens, score))
                    continue

                input_embeddings = token_embedding(input_tokens)
                seq_len = input_tokens.size(1)
                tgt_mask = generate_causal_mask(seq_len, device)

                decoded = decoder(
                    x=input_embeddings,
                    memory=image_feature,
                    src_mask=None,
                    tgt_mask=tgt_mask
                )

                logits = output_projection(decoded[:, -1, :])
                log_probs = torch.log_softmax(logits, dim=-1)

                topk_log_probs, topk_tokens = log_probs.topk(beam_size, dim=-1)
                
                for k in range(beam_size):
                    next_token = topk_tokens[0, k].unsqueeze(0).unsqueeze(0)
                    new_score = score + topk_log_probs[0, k].item()
                    new_tokens = torch.cat([input_tokens, next_token], dim=1)
                    new_beams.append((new_tokens, new_score))
            
            # Keep only top `beam_size`
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]

            # Stop if all beams are completed
            if all(b[0][0, -1].item() == eos_token for b in beams):
                break

        completed += beams
        completed.sort(key=lambda x: x[1], reverse=True)

        best_tokens = completed[0][0].squeeze().tolist()

        if best_tokens[0] == sos_token:
            best_tokens = best_tokens[1:]
        if eos_token in best_tokens:
            best_tokens = best_tokens[:best_tokens.index(eos_token)]

        best_tokens = [token for token in best_tokens if token != 0]

        caption = tokenizer.decode(best_tokens)
        return caption

if __name__ == "__main__":

    # Training
    train = True
    if train is True:
        train_decoder(
            decoder=decoder,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            best_bleu=best_bleu,
            num_epochs=num_epochs
        )
        print("Training completed.")
    ###
    output = False
    if output is True:
        checkpoint = torch.load(f"/home/proj25gr4/proj25gr4/src/models/{folder}/decoder_model_final.pth", map_location='cpu')

        decoder.load_state_dict(checkpoint['decoder_state_dict'])
        token_embedding.load_state_dict(checkpoint['token_embedding_state_dict'])
        output_projection.load_state_dict(checkpoint['output_projection_state_dict'])

        decoder.eval()
        token_embedding.eval()
        output_projection.eval()

        # Generate sample captions
        print("\nGenerated captions on training examples:")
        for i in range(20):
            #sample_feature = image_features[i].to(device)
            sample_feature = image_features[i].to(device)
            caption = generate_caption(
                image_feature=sample_feature,
                decoder=decoder,
                token_embedding=token_embedding,
                output_projection=output_projection,
                tokenizer=tokenizer,
                temperature=0.1
            )
            beam_caption = generate_caption_beam(
                image_feature=sample_feature,
                decoder=decoder,
                token_embedding=token_embedding,
                output_projection=output_projection,
                tokenizer=tokenizer,
                beam_size=10
            )
            sample_id = captions[i]
            real_caption = lookup_table.get(sample_id, "UNKNOWN")
            print(f"[{i}] Generated: {caption}")
            #print(f"[{i}] Beam Search: {beam_caption}")
            print(f"[{i}] Original: {real_caption}\n")


    # Tensorboard: tensorboard --logdir=runs_decoder