import torch
import torch.nn as nn

class DecoderLayer(nn.Module):
    def __init__(self, *, d_model, self_attn, src_attn, feed_forward, dropout=0.1):
        super().__init__()
        self.size = d_model # token embedding size
        self.self_attn = self_attn # self attention module
        self.src_attn = src_attn # source attention module
        self.feed_forward = feed_forward # feed forward module
        self.dropout = nn.Dropout(dropout) # probability of dropping out
        if self.src_attn is not None:
            self.norm_src_attn = nn.LayerNorm([d_model])
        self.norm_ff = nn.LayerNorm([d_model])
        self.is_save_ff_input = False

#TODO was machen wir mit den masken??
    def forward(self, *, x: torch.Tensor, mask: torch.Tensor, src: torch.Tensor, src_mask: torch.Tensor):
        z = self.norm_self_attn(x) # normalize vectors before doing self attention
        self_attn = self.self_attn(query = z, key = z, mask = mask) # run through self attention
        x = x + self.dropout(self_attn) # add self attention results
        if src is not None: # if source is provided (decoder layer paying attention to encoder outputs)
            z = self.norm_src_attn(x)
            attn_src = self.src_attn(query=z, key=src, value=src, mask=src_mask)
            x = x + self.dropout(attn_src)
        z = self.norm_ff(x) # normalize for ff
        if self.is_save_ff_input: # save input to ff-layer if specified
            self.ff_input = z.clone()
        ff = self.feed_forward(z) # pass through feed-forward network
        x = x + self.dropout(ff) # add feed-forward results back
        return x