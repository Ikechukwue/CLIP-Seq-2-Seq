import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import sys
sys.path.append("/home/proj25gr4/CLIP")
from clip.model import CLIP
from clip.simple_tokenizer import SimpleTokenizer
from decoder_layer import DecoderLayer
from decoder import CaptionDecoder
from decoder_dataset import DecoderDataset, decoder_collate
import os
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.tensorboard import SummaryWriter
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Load data
data_path = "/home/proj25gr4/proj25gr4/src/data/clip_embeddings.pth"
saved = torch.load(data_path)
image_features = saved['image_features']
captions = saved['captions']

# Load cleaned dataframe
df = pd.read_parquet("/home/proj25gr4/proj25gr4/src/data/cleaned_bear.parquet")
lookup_table = {row['sample_id']: row['caption'] for _, row in df.iterrows()}

# Parameters
context_length = 77
vocab_size = 49408
embedding_dim = 512
num_epochs = 3
batch_size = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    self_attn=nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=8, batch_first=True),
    src_attn=nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=8, batch_first=True),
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
try:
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
    )
    clip_checkpoint = torch.load("/home/proj25gr4/proj25gr4/models/best.pth", map_location=device)
    clip_model.load_state_dict(clip_checkpoint)
    
    # Copy CLIP's token embeddings
    with torch.no_grad():
        token_embedding.weight.copy_(clip_model.token_embedding.weight)
    print("Initialized token embeddings with CLIP weights")
except:
    print("Could not load CLIP weights, using random initialization")

output_projection = nn.Linear(embedding_dim, vocab_size).to(device)

# Initialize output projection with CLIP's text projection (transposed)
try:
    with torch.no_grad():
        output_projection.weight.copy_(clip_model.token_embedding.weight.T)
    print("Initialized output projection with CLIP weights")
except:
    print("Using random initialization for output projection")

# Optimizer and Loss
loss_fn = nn.CrossEntropyLoss(ignore_index=0)
optimizer = torch.optim.AdamW(
    list(decoder.parameters()) +
    list(token_embedding.parameters()) +
    list(output_projection.parameters()),
    lr=1e-4,
    weight_decay=0.01  # Add weight decay for regularization
)

# Add learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.8)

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
    """Compute smoothed BLEU score for a single prediction-target pair."""
    # Use method1 for smoothing: to avoid that short sentences get a zero BLEU score
    smoothing = SmoothingFunction().method1
    # method sentence_bleu expects lists of tokens, so we split the strings from the real and generated sentences into lists
    return sentence_bleu([target_text.split()], pred_text.split(), smoothing_function=smoothing)

def evaluate(decoder, token_embedding, output_projection, val_loader, loss_fn, tokenizer, writer=None, epoch=None):
    decoder.eval()
    total_loss = 0
    total_bleu = 0
    total_correct = 0
    total_tokens = 0
    total_length = 0
    num_batches = 0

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

            # BLEU score calculation, how good the generated captions are compared to the real captions
            # Decode predicted and target token sequences into text
            pred_text = tokenizer.decode(pred_tokens)   
            tgt_text = tokenizer.decode(tgt_tokens)

            total_bleu += compute_bleu(pred_text, tgt_text)

            # Token-wise accuracy
            mask = torch.tensor(tgt_tokens) != 0
            correct = (torch.tensor(pred_tokens) == torch.tensor(tgt_tokens)) & mask
            total_correct += correct.sum().item()
            total_tokens += mask.sum().item()

            total_length += len(pred_tokens)
        num_batches += 1

# calculate average metrics per epoch
    avg_loss = total_loss / num_batches if num_batches else float('inf')
    avg_bleu = total_bleu / num_batches if num_batches else 0.0
    avg_accuracy = total_correct / total_tokens if total_tokens else 0.0
    avg_length = total_length / (len(val_loader.dataset) or 1)

    # Optional logging
    if writer and epoch is not None:
        writer.add_scalar("Metrics/BLEU", avg_bleu, epoch)
        writer.add_scalar("Metrics/Accuracy", avg_accuracy, epoch)
        writer.add_scalar("Metrics/AvgCaptionLength", avg_length, epoch)

    return avg_loss

# Evaluating the decoder
def train_decoder(decoder, dataloader, optimizer, scheduler, device, num_epochs=10):
    print("Start Training\n")
    decoder.train()
    
    for epoch in range(num_epochs):
        decoder.train()
        total_loss = 0.0
        num_batches = 0

        for batch in dataloader:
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

        val_loss = evaluate(decoder,
                            token_embedding,
                            output_projection,
                            val_loader,
                            loss_fn,
                            tokenizer=tokenizer,
                            writer=writer,
                            epoch=epoch
                            )
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")

        # TensorBoard Logging
        writer.add_scalar("Loss/train", avg_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            save_checkpoint(decoder, token_embedding, output_projection, epoch + 1, avg_loss)
    
    # Final evaluation on test set
    test_loss = evaluate(decoder, token_embedding, output_projection, test_loader, loss_fn)
    print(f"Test Loss: {test_loss:.4f}")

    # Save final model
    save_final_model(decoder, token_embedding, output_projection)

    # Hyperparameter Summary TensorBoard
    writer.add_hparams(
    {
        'epochs': num_epochs,
        'batch_size': batch_size,
        'dataset_size': len(train_dataset),
    },
    {
        'final_loss': avg_loss,
        'final_val_loss': val_loss,
    }
)
    writer.close()

def save_checkpoint(decoder, token_embedding, output_projection, epoch, loss):
    checkpoint_dir = "/home/proj25gr4/proj25gr4/src/models/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    torch.save({
        "epoch": epoch,
        "loss": loss,
        "decoder_state_dict": decoder.state_dict(),
        "token_embedding_state_dict": token_embedding.state_dict(),
        "output_projection_state_dict": output_projection.state_dict()
    }, os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pth"))

def save_final_model(decoder, token_embedding, output_projection):
    model_save_dir = "/home/proj25gr4/proj25gr4/src/models"
    os.makedirs(model_save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    torch.save({
        "decoder_state_dict": decoder.state_dict(),
        "token_embedding_state_dict": token_embedding.state_dict(),
        "output_projection_state_dict": output_projection.state_dict()
    }, os.path.join(model_save_dir, f"decoder_model.pth"))
    print(f"Final model saved at: {model_save_dir}/decoder_model.pth")

def generate_caption(image_feature, decoder, token_embedding, output_projection, tokenizer, max_length=50, temperature=0.7):
    """Generate caption with improved decoding strategy."""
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
            
            logits = output_projection(decoded[:, -1, :])  # Only last position
            
            # Apply temperature for more diverse outputs
            if temperature > 0:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            
            input_tokens = torch.cat([input_tokens, next_token], dim=1)
            
            if next_token.item() == eos_token:
                break
        
        # Convert to caption
        token_ids = input_tokens.squeeze().tolist()
        
        # Remove start token
        if token_ids[0] == sos_token:
            token_ids = token_ids[1:]
        
        # Remove end token if present
        if eos_token in token_ids:
            token_ids = token_ids[:token_ids.index(eos_token)]
        
        # Filter out padding tokens
        token_ids = [token for token in token_ids if token != 0]
        
        caption = tokenizer.decode(token_ids)
        return caption


# Training
train_decoder(
    decoder=decoder,
    dataloader=train_loader,
    optimizer=optimizer,
    scheduler=scheduler,
    device=device,
    num_epochs=num_epochs
)

# Generate sample captions
print("\nGenerated captions on training examples:")
for i in range(5):
    sample_feature = image_features[i]
    caption = generate_caption(
        image_feature=sample_feature,
        decoder=decoder,
        token_embedding=token_embedding,
        output_projection=output_projection,
        tokenizer=tokenizer,
        temperature=0.7
    )
    sample_id = captions[i]
    real_caption = lookup_table.get(sample_id, "UNKNOWN")
    print(f"[{i}] Generated: {caption}")
    print(f"[{i}] Original: {real_caption}")


# Tensorboard: tensorboard --logdir=runs_decoder