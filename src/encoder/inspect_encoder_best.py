import torch

# script to inspect the model and check if it has been saved correctly

# Load the checkpoint file
checkpoint_path = "/home/proj25gr4/proj25gr4/models/best.pth"
checkpoint = torch.load(checkpoint_path, map_location="cpu")

# Print the top-level keys of the checkpoint
print("Checkpoint keys:")
print(checkpoint.keys())

# inspect if it contains model weights directly or inside a state_dict
if isinstance(checkpoint, dict):
    if "token_embedding.weight" in checkpoint:
        print("Found direct weight: token_embedding.weight")
    elif "state_dict" in checkpoint:
        print("Contains a state_dict with the following keys:")
        for key in checkpoint["state_dict"]:
            print(f" - {key}")
    else:
        print("Unusual structure. Please inspect manually.")
else:
    print("The checkpoint is not a dictionary.")
