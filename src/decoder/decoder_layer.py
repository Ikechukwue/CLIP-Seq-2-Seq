import torch
import torch.nn as nn

class DecoderLayer(nn.Module):
    def __init__(self, *, d_model, self_attn, src_attn, feed_forward, dropout=0.1):
        super().__init__()
        self.size = d_model
        
        # Attention and feed-forward modules
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.dropout = nn.Dropout(dropout)
        
        # Layer normalizations
        self.norm_self_attn = nn.LayerNorm(d_model)
        self.norm_src_attn = nn.LayerNorm(d_model) if src_attn is not None else None
        self.norm_ff = nn.LayerNorm(d_model)
        
        # Optional: save input to FF layer
        self.is_save_ff_input = False
    
    def forward(
        self,
        *,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        src: torch.Tensor = None,
        src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        # Self-attention block
        z = self.norm_self_attn(x)
        self_attn_output, _ = self.self_attn(
            query=z, key=z, value=z, 
            attn_mask=mask, 
            need_weights=False
        )
        x = x + self.dropout(self_attn_output)
        
        # Cross-attention block (if encoder output is provided)
        if src is not None and self.src_attn is not None:
            z = self.norm_src_attn(x)
            cross_attn_output, _ = self.src_attn(
                query=z, key=src, value=src, 
                attn_mask=src_mask, 
                need_weights=False
            )
            x = x + self.dropout(cross_attn_output)
        
        # Feed-forward block
        z = self.norm_ff(x)
        if self.is_save_ff_input:
            self.ff_input = z.clone()
        ff_output = self.feed_forward(z)
        x = x + self.dropout(ff_output)
        
        return x