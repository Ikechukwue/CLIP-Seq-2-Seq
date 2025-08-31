import torch

# script to inspect the model and check if it has been saved correctly

# Path to your decoder model checkpoint
checkpoint_path = "/home/proj25gr4/proj25gr4/src/models/checkpoints/checkpoint_epoch_30.pth"

# Load checkpoint
checkpoint = torch.load(checkpoint_path, map_location="cpu")

# Print all top-level keys
print("Top-level keys in checkpoint:")
print(checkpoint.keys())

# Optional: print shapes of parameter tensors
print("\nParameter tensor shapes:")
for key in checkpoint:
    if isinstance(checkpoint[key], dict):
        print(f"\n[{key}]")
        for param_name, tensor in checkpoint[key].items():
            print(f"{param_name:40}  -->  {tuple(tensor.shape)}")
