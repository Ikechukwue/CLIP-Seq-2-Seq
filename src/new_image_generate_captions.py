import torch
from PIL import Image
import torchvision.transforms as T
import os
import sys
sys.path.append("/home/proj25gr4/CLIP")
from clip.model import CLIP
from clip.simple_tokenizer import SimpleTokenizer
from decoder import CaptionDecoder
from decoder_layer import DecoderLayer
import torch.nn as nn

image_path = "/home/proj25gr4/CLIP/data/test_images"   # TODO Path to the image directory, modify as needed
decoder_model_path = decoder_model_path = "/home/proj25gr4/proj25gr4/src/models/decoder_model_best.pth"
clip_model_path = "/home/proj25gr4/models/best.pth"     # first model/encoder
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

context_length = 77
vocab_size = 49408
embedding_dim = 512

# Tokenizer
tokenizer = SimpleTokenizer()
sos_token = tokenizer.encoder["<|startoftext|>"]
eos_token = tokenizer.encoder["<|endoftext|>"]

# Image Preprocessing
preprocess = T.Compose([
    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.6221, 0.5887, 0.5522], std=[0.3104, 0.3118, 0.3286])
])

# Load Clip model
clip_model = CLIP(
    embed_dim=embedding_dim,
    image_resolution=224,
    vision_layers=12,
    vision_width=768,
    vision_patch_size=32,
    context_length=context_length,
    vocab_size=vocab_size,
    transformer_width=embedding_dim,
    transformer_heads=8,
    transformer_layers=12
).to(device)
clip_model.load_state_dict(torch.load(clip_model_path, map_location=device))
clip_model.eval()


# Decoder Model
# batch first = True: input shape is (batch_size, seq_len, embedding_dim)
# Self Attention = num_heads=8: input is split into 8 parts, that learn parallelly, casual masking
# SrcAttention = Cross Attention: focus on image-embedding
# Feed Forward = 2048: Multilayer Perceptron; refine representation, resize vector dimension to 2048 and back to 512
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
token_embedding = nn.Embedding(vocab_size, embedding_dim).to(device)
output_projection = nn.Linear(embedding_dim, vocab_size).to(device)

# Load our decoder model
checkpoint = torch.load(decoder_model_path, map_location=device)   # load best model dictionary
decoder.load_state_dict(checkpoint['decoder_state_dict']) # load state dict loads weights into model
token_embedding.load_state_dict(checkpoint['token_embedding_state_dict']) # load token embedding
output_projection.load_state_dict(checkpoint['output_projection_state_dict'])   # load output projection, probability distribution of tokens in the vocabulary


# future values are masked, so that the model cannot see them during training
def generate_causal_mask(seq_len):
    mask = torch.full((seq_len, seq_len), float('-inf'))    # Initialize mask with -inf
    mask = torch.triu(mask, diagonal=1)                     # Set upper triangular part to -inf, only keeping the values from the diagonal until the lower part (Obere Dreiecksmatrix)
    mask = mask.to(device)                                   # Move mask to the same device as the model
    return mask


def generate_caption(image_tensor, max_length=50, temperature=0.7):
    # Set models to evaluation mode (disables dropout, etc.)
    decoder.eval()
    token_embedding.eval()
    output_projection.eval()

    with torch.no_grad():  # Disable gradient calculation (inference only)
        # Add batch dimension and move image to the correct device
        image_tensor = image_tensor.unsqueeze(0).to(device)  # Shape: [1, 3, 224, 224]

        # Encode image using the CLIP image encoder → get image embedding
        image_feature = clip_model.encode_image(image_tensor)  # Shape: [1, 512]
        image_feature = image_feature.unsqueeze(1)  # Shape: [1, 1, 512] for cross-attention

        # Start the sequence with the <SOS> (start of text) token
        input_tokens = torch.tensor([[sos_token]], dtype=torch.long).to(device)  # Shape: [1, 1]

        # Autoregressive decoding loop
        for _ in range(max_length):
            # Convert tokens into embeddings
            input_embeddings = token_embedding(input_tokens)  # Shape: [1, seq_len, 512]

            # Generate causal mask to prevent seeing future tokens
            tgt_mask = generate_causal_mask(input_embeddings.size(1))  # Shape: [seq_len, seq_len]

            # Run the decoder: attends to both past tokens and image embedding
            decoded = decoder(
                x=input_embeddings,
                memory=image_feature,
                src_mask=None,
                tgt_mask=tgt_mask
            )

            # Project the last decoded token to vocabulary space
            logits = output_projection(decoded[:, -1, :])  # Shape: [1, vocab_size]

            # Apply temperature for sampling diversity
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)

            # Sample from the probability distribution (stochastic decoding)
            next_token = torch.multinomial(probs, 1)  # Shape: [1, 1]

            # Append next token to the input sequence
            input_tokens = torch.cat([input_tokens, next_token], dim=1)

            # Stop if <EOS> (end of text) token is generated
            if next_token.item() == eos_token:
                break

        # Extract token IDs as a list
        token_ids = input_tokens.squeeze().tolist()

        # Remove <SOS>, <EOS>, and padding tokens
        token_ids = [t for t in token_ids if t not in [sos_token, eos_token, 0]]

        # Decode token IDs into a text caption
        return tokenizer.decode(token_ids)

# Main execution

print("Generated Caption")

for fname in os.listdir(image_path):
    if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.avif')):  # Skip non-image files
        continue

    full_path = os.path.join(image_path, fname)     # Construct full path to the image file
    try:
        image = Image.open(full_path).convert("RGB")     #Open image and convert to RGB
        image_tensor = preprocess(image)                # Preprocess the image into a tensor

    except Exception as e:
        print(f"Error while loading {fname}: {e}")
        continue


    caption = generate_caption(image_tensor)        # Generate caption for the image
    print(f"{fname} --> {caption}")                 # Print the filename and its generated caption