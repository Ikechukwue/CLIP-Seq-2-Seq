import torch
import torch.nn as nn
import copy  # Import copy to create deep copies of modules
from decoder_layer import DecoderLayer as decoder_layer  # Import the decoder layer from the layer module

class CaptionDecoder(nn.Module):
    def __init__(self, layer: decoder_layer, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])  # Create a list of decoder layers
        self.norm = nn.LayerNorm(layer.size) # Normalization layer for the output of the decoder

# TODO masken??
    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor, tgt_mask: torch.Tensor):
        for layer in self.layers:
            x = layer(x=x, mask=tgt_mask, src=memory, src_mask=src_mask) # Pass through each decoder layer
        return self.norm(x) # Normalize the output of the decoder