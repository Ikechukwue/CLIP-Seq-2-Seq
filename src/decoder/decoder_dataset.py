import torch
from torch.utils.data import Dataset
import sys
sys.path.append("/home/proj25gr4/CLIP")
from clip.simple_tokenizer import SimpleTokenizer



class DecoderDataset(Dataset):
    def __init__(self, image_features, caption_ids, lookup_table, context_length=77):
        """
        Args:
            image_features (Tensor): Tensor of image features.
            caption_ids (List[Any]): List of caption IDs (not strings).
            lookup_table (Dict[Any, str]): Mapping from caption ID to actual caption string.
            context_length (int): Max sequence length including <SOS> and <EOS>.
        """
        self.image_features = image_features
        self.caption_ids = caption_ids
        self.lookup_table = lookup_table
        self.context_length = context_length
        self.tokenizer = SimpleTokenizer()
        
    def __len__(self):
        return len(self.caption_ids)
    
    def __getitem__(self, idx):
        try:
            image_feature = self.image_features[idx]
            caption_id = self.caption_ids[idx]

            # Lookup caption string
            caption = self.lookup_table.get(caption_id, None)
            if caption is None:
                raise ValueError(f"Missing caption for ID: {caption_id}")
            
            # Tokenize with proper handling
            sos_token = self.tokenizer.encoder["<|startoftext|>"]
            eos_token = self.tokenizer.encoder["<|endoftext|>"]
            caption_tokens = self.tokenizer.encode(caption)[: self.context_length - 2]

            tokens = [sos_token] + caption_tokens + [eos_token]
            tokens += [0] * (self.context_length - len(tokens))

            input_tokens = tokens[:-1]
            target_tokens = tokens[1:]
            
            return {
                "image_feature": image_feature.clone().detach().float(),
                "input_tokens": torch.tensor(input_tokens, dtype=torch.long),
                "target_tokens": torch.tensor(target_tokens, dtype=torch.long)
            }
            
        except Exception as e:
            print(f"Error processing item {idx}: {e}")
            return None

# filter out None values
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
