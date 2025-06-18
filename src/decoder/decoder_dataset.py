import torch
from torch.utils.data import Dataset
import sys
sys.path.append("/home/proj25gr4/CLIP")
from clip.model import CLIP
from clip.simple_tokenizer import SimpleTokenizer

# WORK IN PROGRESS (könnt aber auch Dinge ändern :D)

# define dataset for the decoder
class DecoderDataset(Dataset):
    def __init__(self, image_features, captions, context_length=77):
        self.image_features = image_features
        self.captions = captions
        self.context_length = context_length
        self.Tokenizer = SimpleTokenizer()

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        image_feature = self.image_features[idx]
        caption = self.captions[idx]
        
        # Tokenize the caption, SOS token zeigt beginn an start of sentence; EOS End of sentence
        # cut off at context length
        tokens = [self.Tokenizer.encoder["<|startoftext|>"]] + \
                 self.Tokenizer.encode(caption)[:self.context_length - 2] + \
                 [self.Tokenizer.encoder["<|endoftext|>"]]

        # Pad or truncate the tokens to the context length
        if len(tokens) < self.context_length:
            tokens += [0] * (self.context_length - len(tokens))
        
        # Preparation for Teacher Forcing
        input_tokens = tokens[:-1]                                  # Input tokens are all but the last token visable for the model in training   
        target_tokens = tokens[1:]                                  # Target tokens are all but the first token

        return {
            "image_feature": image_feature.clone().detach().float(),
            "input_tokens": torch.tensor(input_tokens, dtype=torch.long),
            "target_tokens": torch.tensor(target_tokens, dtype=torch.long)
        }


def decoder_collate(batch):
    batch = [item for item in batch if item is not None]

    if len(batch) == 0:
        return None

    image_features = torch.stack([item['image_feature'] for item in batch])
    input_tokens = torch.stack([item['input_tokens'] for item in batch])
    target_tokens = torch.stack([item['target_tokens'] for item in batch])

    return {
        "image_features": image_features,
        "input_tokens": input_tokens,
        "target_tokens": target_tokens
    }

