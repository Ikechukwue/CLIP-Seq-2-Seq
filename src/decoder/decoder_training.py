import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from clip.simple_tokenizer import SimpleTokenizer
from decoder_layer import DecoderLayer
from decoder import CaptionDecoder
from decoder_dataset import DecoderDataset, decoder_collate

# WORK IN PROGRESS (könnt aber auch Dinge ändern :D)

# load data
data_path = "/home/proj25gr4/proj25gr4/data/clip_embeddings.pth"
saved = torch.load(data_path)
image_features = saved['image_features']
captions = saved['captions']

# Parameters
context_length = 77
vocab_size = 49408              # Size of the words known to CLIP
embedding_dim = 512
num_epochs = 10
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


# Training Loop

print("Start Training\n")
def train_decoder(model, dataloader, optimizer, device, num_epochs=10):
    for epoch in range(num_epochs):
        model.train()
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

            # Forward pass through the decoder
            decoded_output = decoder(                   # from class decoder.py
                x=input_embeddings,
                memory=image_features,
                src_mask=None,  # Assuming no source mask is needed for image features
                tgt_mask=None   # Assuming no target mask is needed for training
            )
            logits = output_projection(decoded_output)

            # Compute loss with teacher forcing
            loss = loss_fn(logits.view(-1, logits.size(-1)), target_tokens.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_loss:.4f}")

# we could save checkpoints here
# and we also need to save the model after training
# some parameters to evaluate the model later (BLEU Score zB, generierte caption mit echter caption vergleichen)
# def generate caption (neue klasse?)
# 


train_decoder(
    model=decoder,
    dataloader=dataloader,
    optimizer=optimizer,
    device=device,
    num_epochs=num_epochs
)
