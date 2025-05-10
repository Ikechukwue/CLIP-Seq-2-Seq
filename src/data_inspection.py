import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

file_path = '/data/langer/LAION/laion/dragon.parquet'

df = pd.read_parquet(file_path)
print(df.head())
print(df.columns)

def filter_valid_images(dataframe, image_dir):
    valid_rows = []
    for idx, row in dataframe.iterrows():
        sample_id = row['sample_id']
        extensions = ['.jpg', '.png', '.jpeg']
        image_path = None

        # Check if the image file exists
        for ext in extensions:
            potential_path = os.path.join(image_dir, f"{sample_id}{ext}")
            if os.path.exists(potential_path):
                image_path = potential_path
                break

        if image_path is None:
            continue  # Skip if the image does not exist

        # Check if the image is valid
        try:
            with Image.open(image_path) as img:
                img.verify()  # Verify that the image is not corrupted
            valid_rows.append(row)  # Add the valid row to the list
        except (OSError, IOError):
            continue  # Skip if the image is corrupted

    # Create a new DataFrame with only valid rows
    return pd.DataFrame(valid_rows)

class ImageDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        sample_id = self.dataframe.iloc[idx]['sample_id']
        caption = self.dataframe.iloc[idx]['caption']  # Assuming 'caption' column exists
        extensions = ['.jpg', '.png', '.jpeg']
        image_path = None

        # Find the correct image file
        for ext in extensions:
            potential_path = os.path.join(self.image_dir, f"{sample_id}{ext}")
            if os.path.exists(potential_path):
                image_path = potential_path
                break

        if image_path is None:
            return None

        # Load the image with error handling
        try:
            image = Image.open(image_path).convert('RGB')
        except (OSError, IOError):
            return None

        # Apply transformations if provided
        if self.transform:
            image = self.transform(image)

        return image, caption  # Return both the image and the caption
    
# Define transformations (e.g., convert to tensor, normalize)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),  # Convert image to tensor
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize
])

# Define collate_fn to filter out None values
def collate_fn(batch):
    # Filter out None values
    batch = [item for item in batch if item is not None]
    
    # Separate images and captions
    images, captions = zip(*batch)
    
    # Stack images into a tensor
    images = torch.stack(images)
    
    return images, captions  # Return images and captions as separate outputs

# Filter the DataFrame
image_dir = '/data/langer/LAION/laion/images'
filtered_df = filter_valid_images(df, image_dir)

# Create the dataset and dataloader with the filtered DataFrame
dataset = ImageDataset(filtered_df, image_dir, transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

# Example: Iterate through the dataloader
for batch in dataloader:
    images, captions = batch
    print(images.shape)  # Each batch is a tensor of shape [batch_size, 3, H, W]
    print(captions)  # Print the captions
    break

