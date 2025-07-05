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
from decoder_layer import DecoderLayer
from caption_decoder import CaptionDecoder
from decoder_dataset import DecoderDataset, decoder_collate
from torch.utils.tensorboard.writer import SummaryWriter
import evaluate
from tqdm import tqdm


# WORK IN PROGRESS (könnt aber auch Dinge ändern :D)

# we need to save the model after training
# some parameters to evaluate the model later (BLEU Score zB, generierte caption mit echter caption vergleichen)
# 
# some parameters to evaluate the model later (BLEU Score zB, generierte caption mit echter caption vergleichen) 


# load data
data_path = "/home/proj25gr4/proj25gr4/data/clip_embeddings.pth"
data_path = "/home/proj25gr4/proj25gr4/src/data/clip_embeddings.pth"
saved = torch.load(data_path)
image_features = saved['image_features']
captions = saved['captions']

# Parameters
context_length = 77
vocab_size = 49408              # Size of the words known to CLIP
embedding_dim = 512
num_epochs = 10
num_epochs = 30
batch_size = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset and DataLoader
dataset = DecoderDataset(image_features, captions, context_length)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=decoder_collate)

# build decoder model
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
decoder  = CaptionDecoder(layer=decoder_layer, n_layers=6).to(device)
token_embedding = nn.Embedding(vocab_size, embedding_dim).to(device)    # input token ids, output embedding vectors
output_projection = nn.Linear(embedding_dim, vocab_size).to(device)     # converts vector embeddings back to assumed token ids

# Optimizer and Loss

loss_fn = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding tokens (0), compares logits with target tokens
# takes loss and updates the model parameters
optimizer = optimizer = torch.optim.AdamW(
    list(decoder.parameters()) +
    list(token_embedding.parameters()) +
    list(output_projection.parameters()),
    lr=1e-4
)


# Implement Masking
def generate_causal_mask(seq_len: int, device: torch.device):
    """
    Create a causal attention mask (triangular) for autoregressive decoding.
    Shape: [seq_len, seq_len] with -inf in the upper triangle
    """
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    return mask.to(device)
# Training Loop

print("Start Training\n")

def train_decoder(decoder, dataloader, optimizer, device, num_epochs=10):
    print("Start Training\n")
    decoder.train()
    for epoch in range(num_epochs):
        decoder.train()
        
        total_loss = 0.0

        for batch in dataloader:
            if batch is None:
                continue

            image_features = batch['image_features'].unsqueeze(1).to(device)
            input_tokens = batch['input_tokens'].to(device)
            target_tokens = batch['target_tokens'].to(device)

            optimizer.zero_grad()

            # Token --> Embedding
            input_embeddings = token_embedding(input_tokens)

            # Generate causal mask: shape [T, T] for MultiheadAttention
            tgt_seq_len = input_tokens.size(1)
            causal_mask = generate_causal_mask(tgt_seq_len, device=device)
            # Forward pass through the decoder
            decoded_output = decoder(                   # from class decoder.py
                x=input_embeddings,
                memory=image_features,
                src_mask=None,  # Assuming no source mask is needed for image features
                tgt_mask=None   # Assuming no target mask is needed for training
                tgt_mask=causal_mask
            )
            logits = output_projection(decoded_output)

            # Compute loss with teacher forcing
            loss = loss_fn(logits.view(-1, logits.size(-1)), target_tokens.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_loss:.4f}")

    model_save_path = "/home/proj25gr4/proj25gr4/src/models/decoder.pth"
    os.makedirs(model_save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.save({
        "decoder_state_dict": decoder.state_dict(),
        "token_embedding_state_dict": token_embedding.state_dict(),
        "output_projection_state_dict": output_projection.state_dict()
    }, os.path.join(model_save_path, f"decoder_model_{timestamp}.pth"))
    print(f"Model saved at: {model_save_path}/decoder_model_{timestamp}.pth")


def save_checkpoint(decoder, token_embedding, output_projection, epoch, loss):
    checkpoint_dir = "/home/proj25gr4/proj25gr4/src/models/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    torch.save({
        "epoch": epoch,
        "loss": loss,
        "decoder_state_dict": decoder.state_dict(),
        "token_embedding_state_dict": token_embedding.state_dict(),
        "output_projection_state_dict": output_projection.state_dict(),
    }, os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pth"))

def save_final_model(decoder, token_embedding, output_projection, suffix="final"):
    model_save_dir = "/home/proj25gr4/proj25gr4/src/models/test/20_tokens_0628"
    os.makedirs(model_save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"decoder_model_{suffix}.pth"
    save_path = os.path.join(model_save_dir, filename)
    
    checkpoint = {
        "decoder_state_dict": decoder.state_dict(),
        "token_embedding_state_dict": token_embedding.state_dict(),
        "output_projection_state_dict": output_projection.state_dict(),
    }
    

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
    train_decoder(
        decoder=decoder,
        dataloader=train_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=num_epochs
    )
    print("Training completed.")

    output = False
    if output is True:
        checkpoint = torch.load("/home/proj25gr4/proj25gr4/src/models/decoder_model_best_0407.pth", map_location='cpu')

        decoder.load_state_dict(checkpoint['decoder_state_dict'])
        token_embedding.load_state_dict(checkpoint['token_embedding_state_dict'])
        output_projection.load_state_dict(checkpoint['output_projection_state_dict'])

        decoder.eval()
        token_embedding.eval()
        output_projection.eval()

        # Generate sample captions
        print("\nGenerated captions on training examples:")
        for i in range(10):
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