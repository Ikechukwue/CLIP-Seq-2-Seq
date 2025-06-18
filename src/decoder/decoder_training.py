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

# WORK IN PROGRESS (könnt aber auch Dinge ändern :D)
# we need to save the model after training
# some parameters to evaluate the model later (BLEU Score zB, generierte caption mit echter caption vergleichen) 


# load data
data_path = "/home/proj25gr4/proj25gr4/src/data/clip_embeddings.pth"
saved = torch.load(data_path)
image_features = saved['image_features']
captions = saved['captions']

# Parameters
context_length = 77
vocab_size = 49408              # Size of the words known to CLIP
embedding_dim = 512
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


def train_decoder(decoder, dataloader, optimizer, device, num_epochs=10):
    print("Start Training\n")
    decoder.train()
    for epoch in range(num_epochs):
        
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
# TODO we could save checkpoints here


def generate_caption(image_feature, decoder, token_embedding, output_projection, tokenizer, max_length=77):
    
    # Evaluation mode
    decoder.eval()
    token_embedding.eval()
    output_projection.eval()   # input vector, output token ids

    with torch.no_grad():
        image_feature = image_feature.unsqueeze(0).to(device)       #unsqueeze [512] to [1, 512]
        image_feature = image_feature.unsqueeze(1)  # format image embedding to [Batch, SeqLen, FeatureDim] (1, 1, 512)

        # get start and end from the tokenizer
        sos_token = tokenizer.encoder["<|startoftext|>"]
        eos_token = tokenizer.encoder["<|endoftext|>"]

        input_tokens = torch.tensor([[sos_token]], dtype=torch.long).to(device)

        for _ in range(max_length):
            # Token --> Embedding; [1, T, 512]
            input_embeddings = token_embedding(input_tokens)

             # Generate causal mask (triangular)
            seq_len = input_tokens.size(1)
            tgt_mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1).to(device)

            decoded = decoder(
                x=input_embeddings,
                memory=image_feature,
                src_mask=None,
                tgt_mask=tgt_mask
            )
            
            logits = output_projection(decoded) # 

            last_logits = logits[:, -1, :]           #take the last token's prediction logits
            next_token = torch.argmax(last_logits, dim=-1).unsqueeze(0)  # take the token with the highest probability

            input_tokens = torch.cat([input_tokens, next_token], dim=1) # add the predicted token (next_token) to the input sequence (input_tokens)
            
            if next_token.item() == eos_token:
                break

        # Remove SOS and EOS
        token_ids = input_tokens.squeeze().tolist()
        # If SOS is present, cut off until then
        if sos_token in token_ids:
            token_ids = token_ids[token_ids.index(sos_token) + 1:]  # remove the start token from the list
        # If EOS is present, cut off until then
        if eos_token in token_ids:
            token_ids = token_ids[:token_ids.index(eos_token)]

        caption = tokenizer.decode(token_ids)   # convert token ids to string caption

        return caption





train_decoder(
    decoder=decoder,
    dataloader=dataloader,
    optimizer=optimizer,
    device=device,
    num_epochs=num_epochs
)
# Generate sample captions
tokenizer = SimpleTokenizer()
print(tokenizer.decode([0]))
print("\nGenerated captions on training examples:")
for i in range(3):  # just show 3 samples

    sample_feature = image_features[i]
    caption = generate_caption(
        image_feature=sample_feature,
        decoder=decoder,
        token_embedding=token_embedding,
        output_projection=output_projection,
        tokenizer=tokenizer
    )
    print(f"[{i}] {caption}")