import torch
import torch.nn as nn

class CaptionDecoder(nn.Module):
    def __init__(self, embed_dim, vocab_size, hidden_dim = 512, num_layers=2, max_len=77):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8),
            num_layers=num_layers
        )
        self.fc_img = nn.Linear(embed_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, img_features, captions):
        # img_features: [batch_size, embed_dim]
        # captions: [batch_size, seq_len]
    
        img_context = self.fc_img(img_features).unsqueeze(0)  # [1, batch_size, hidden_dim]
        tgt_emb = self.embedding(captions).transpose(0, 1)   # [seq_len, batch, hidden_dim]
        out = self.transformer(tgt_emb, img_context)
        out = self.fc_out(out)  # [seq_len, batch, vocab_size]
        return out.transpose(0, 1)