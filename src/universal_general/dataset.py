import pandas as pd
import os
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import sys
sys.path.append("/home/proj25gr4/CLIP")
import clip
from packaging import version
from clip.simple_tokenizer import SimpleTokenizer
import matplotlib.pyplot as plt
import numpy as np



class CustomDataset(Dataset):

    def __init__(self, dataframe, image_dir, cleaned=False, augment=False):
        self.dataframe = dataframe.copy()   # dataframe will only be changed in this class, not global
        self.image_dir = image_dir
        self.augment = augment

        self.transform = self.transforming()
        
        self.tokenizer = SimpleTokenizer()
        if not cleaned:
            self.lookup_table = self.build_lookup_table()
            self.clean()
            self.drop_missing_images()
        else:
            self.lookup_table = self.build_lookup_table_from_existing()

    def build_lookup_table_from_existing(self):
        lookup = {}
        for sample_id in self.dataframe['sample_id']:
            for ext in ['.jpg', '.png', '.jpeg', '.avif']:
                path = os.path.join(self.image_dir, f"{sample_id}{ext}")
                if os.path.exists(path):
                    lookup[sample_id] = path
                    break
        print(len(lookup), "images found in lookup table.")
        return lookup

    def build_lookup_table(self):
        extensions = ['.jpg', '.png', '.jpeg', '.avif']
        lookup = {}
        not_found_count = 0

        for _, row in self.dataframe.iterrows():    # iterrows(): line by line: Index and content
            sample_id = row['sample_id']
            found_path = None

            for ext in extensions:
                filename = f"{sample_id}{ext}"
                full_path = os.path.join(self.image_dir, filename)
                if os.path.exists(full_path):   # check if the file exists
                    found_path = full_path
                    break
            
            if found_path:
                lookup[sample_id] = found_path  # key = sample_id, value = found_path
            else:
                not_found_count += 1
    
        return lookup



    def clean(self, max_tokens=20):    # clean dataframe
        valid_rows = []
        extensions = ['.jpg', '.png', '.jpeg', '.avif']
        removed = 0

        for _, row in self.dataframe.iterrows():
            sample_id = row['sample_id']
            image_path = None

            # check path
            for ext in extensions:
                potential_path = os.path.join(self.image_dir, f"{sample_id}{ext}")
                if os.path.exists(potential_path):
                    image_path = potential_path
                    break

            if image_path is None:
                removed += 1
                continue
            
            # validate picture
            try:
                with Image.open(image_path) as img:
                    img.verify()  # Verify that the image is not corrupted
            except (OSError, IOError):
                removed += 1
                continue

            # check length of caption and cut if needed
            caption = row['caption']
            if len(self.tokenizer.encode(caption)) > max_tokens:
                    removed += 1
                    continue
            
            valid_rows.append(row)

        self.dataframe = pd.DataFrame(valid_rows)   # overwrite old dataframe with new dataframe

        print(f"Cleaned dataset: removed {removed} samples with invalid images or too-long captions.")
        print(f"Remaining samples: {len(valid_rows)}")


    def drop_missing_images(self):  # clean look up table, remove duplicates
        valid_ids = set(self.dataframe['sample_id'])    # set of lists from the sample_ids without duplicates


        self.dataframe = self.dataframe.drop_duplicates(subset='sample_id')

        updated_lookup = {}

        for sid, path in self.lookup_table.items():
            if sid in valid_ids:
                updated_lookup[sid] = path

        self.lookup_table = updated_lookup


    def __len__(self):  # length of dataframe
        return len(self.dataframe)


    def __getitem__(self, idx):  # load picture - caption pair
        row = self.dataframe.iloc[idx]
        sample_id = row['sample_id']
        caption = row['caption']
        path = self.lookup_table.get(sample_id)

        if path is None:
            return None

        try:
            image = Image.open(path).convert("RGB") # convert to same color space
        except (OSError, IOError):
            return None

        if self.transform:
            image = self.transform(image)

        tokens = self.tokenize(caption)[0]

        return image, tokens, sample_id

    
    def transforming(self):
        base_transforms = [
            transforms.Resize(256),  # shorter side is 256, longer side of the image is proportional --> no distortion
            transforms.CenterCrop(224)  # first resize then crop --> no distortion
        ]

        if self.augment:
            print("Data Augmentation activated")
            base_transforms += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomGrayscale(p=0.1)
            ]

        base_transforms += [
            transforms.ToTensor(),  # image format changed from Height x Width x Channels to C x H x W and scaling pixel values from 0-255 to 0-1
            transforms.Normalize(mean=[0.6221, 0.5887, 0.5522], std=[0.3104, 0.3118, 0.3286])  #  # Mittelwert (Helligkeit Pixel der Kanäle RGB) und Standardabweichung (Variation der Pixelwerte)
        ]

        return transforms.Compose(base_transforms)
        
    def tokenize(self, texts, context_length=77, truncate=True, max_tokens=None):
        if isinstance(texts, str): 
            texts = [texts]

        sot_token = self.tokenizer.encoder["<|startoftext|>"]
        eot_token = self.tokenizer.encoder["<|endoftext|>"]

        all_tokens = []
        for text in texts:
            tokens = self.tokenizer.encode(text)
            
            # hier nur Inhalte kürzen
            if max_tokens is not None:
                tokens = tokens[:max_tokens - 2]  # -2 für SOT und EOT
            
            all_tokens.append([sot_token] + tokens + [eot_token])

        if version.parse(torch.__version__) < version.parse("1.8.0"):
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        else:
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                if truncate:
                    tokens = tokens[:context_length]
                    tokens[-1] = eot_token
                else:
                    raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
            result[i, :len(tokens)] = torch.tensor(tokens)

        return result


    def analyze_token_length(self, percentile = 90):
        token_lengths = [len(self.tokenizer.encode(caption)) for caption in self.dataframe['caption']]
        if not token_lengths:
            print("No valid token lengths found")
            return
        
        data = sorted(token_lengths)
        n = len(data)

        if n % 2 != 0:
            median_len = data[n // 2]
        else:        
            median_len = (data[(n // 2) - 1] + data[n // 2]) / 2
        
        recommended_len = int(np.percentile(data, percentile)) # Ziel: 90 % der tokens komplett abbilden

        max_len = max(data)

        max_index = token_lengths.index(max_len)
        caption_with_max_len = self.dataframe.iloc[max_index]['caption']

        print(f"Max token length: {max_len}")
        print(f"Median token length: {median_len}")
        print(f"Recommended context_length for {percentile}th percentile: {recommended_len}")
        print(f"Caption mit max Länge:\n{caption_with_max_len[:300]}...")

###################### Testblock ###########################
if __name__ == "__main__":
    import pandas as pd

    df = pd.read_parquet("/data/langer/LAION/laion/bear.parquet")

    df = df[df['caption'].str.contains("bear", case=False)] # only captions containing bear

    dataset = CustomDataset(df, "/data/langer/LAION/laion/images", cleaned=True, augment=False)

    # Extract the cleaned DataFrame
#    cleaned_df = dataset.dataframe.copy()

    # Optionally: save to disk for reuse
#    cleaned_df.to_parquet("cleaned_bear.parquet")
#    sample = dataset[0] # first image and token
#    if sample is not None:
#        image, tokens, sample_id = sample
#        print("Image shape:", image.shape)
#        print("Tokens:", tokens)
#    else:
#        print("Kein gültiges Sample gefunden.")

    recommended_len = dataset.analyze_token_length(percentile=90)
