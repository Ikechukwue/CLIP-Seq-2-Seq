import torch
import torch.nn as nn

class CaptionDecoder(nn.Module):
    def __init__(self, embed_dim, vocab_size, hidden_dim=512, num_layers=2, max_len=77):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len

        # create text embeddings
        self.embedding = nn.Embedding(vocab_size, hidden_dim)

        # Transformer-Decoder: image as context for processing tokens
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8),
            num_layers=num_layers
        )

        # linear layers, transform embeddings to current dimension
        self.fc_img = nn.Linear(embed_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, img_features, captions):
        # img_features: [batch_size, embed_dim]  -> Image-Embeddings
        # captions: [batch_size, seq_len]        -> Token-IDs Captions

        # bild embedding to dimensionality, used as context for decoder
        img_context = self.fc_img(img_features).unsqueeze(0)
        # embed captions, transpose for transformer
        tgt_emb = self.embedding(captions).transpose(0, 1)

        # Transformer-Decoder: embeddings with contextual image embeddings
        out = self.transformer(tgt_emb, img_context)
        out = self.fc_out(out)                   
        return out.transpose(0, 1)