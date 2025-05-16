import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class OurDataset(Dataset):

    def __init__(self, dataframe, image_dir, ):
        self.dataframe = dataframe.copy()   # dataframe will only be changed in this class, not global
        self.image_dir = image_dir
        self.lookup_table = self.build_lookup_table()
        self.clean()
        self.drop_missing_images()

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



    def clean(self):    # clean dataframe
        valid_rows = []
        extensions = ['.jpg', '.png', '.jpeg', '.avif']
        removed = 0

    for _, row in self.dataframe.iterrows():
        sample_id = row['sample_id']
        image_path = None

        for ext in extensions:
            potential_path = os.path.join(self.image_dir, f"{sample_id}{ext}")
            if os.path.exists(potential_path):
                image_path = potential_path
                break

        if image_path is None:
            removed += 1
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()  # Verify that the image is not corrupted
                valid_rows.append(row)
        except (OSError, IOError):
            removed += 1
            continue

    self.dataframe = pd.DataFrame(valid_rows)   # overwrite old dataframe with new dataframe



    def drop_missing_images(self):  # clean look up table, remove duplicates
        valid_ids = set(self.dataframe['sample_id'])    # set of lists from the sample_ids without duplicates


        self.dataframe = self.dataframe.drop_duplicates(subset='sample_id')

        updated_lookup = {}

        for sid, path in self.lookup_table.items():
            if sid in valid_ids:
                updated_lookup[sid] = path

        self.lookup_table = updated_lookup


# missing:
# __len__()
#__getitem__()
#collate
#transorm
#tokenize