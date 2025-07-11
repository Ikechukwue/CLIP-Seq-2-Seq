import torch
import torch.nn as nn
import copy
from decoder.decoder_layer import DecoderLayer

class CaptionDecoder(nn.Module):
    def __init__(self, layer: DecoderLayer, n_layers: int):
        super().__init__()
        # Create deep copies of the layer for each decoder layer
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(layer.size)
        
    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor, tgt_mask: torch.Tensor):
        # Pass through each decoder layer
        for layer in self.layers:
            x = layer(x=x, mask=tgt_mask, src=memory, src_mask=src_mask)
        
        # Apply final normalization
        return self.norm(x)
    

    