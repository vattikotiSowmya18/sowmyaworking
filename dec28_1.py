from functools import partial
import numpy as np
from PIL import Image

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator

model = DepthPro2.from_pretrained("apple/DepthPro2-S", precision=torch.float32)
# The focal length estimator all sizes share, for photos and videos without a focal length.
weights = hf_hub_download("apple/DepthPro2-focal", "model.safetensors")
model.fov = FOVEstimator(torch.bfloat16)
model.fov.load_state_dict(load_file(weights))
device = torch.device("cpu")
model = model.to(device).eval()
transform = partial(to_normalized_tensor, device=torch.device("cpu"))

image, f_px = load_rgb("WIN_20261226_18_58_01_Pro.jpg")  # f_px: EXIF focal length, or None
depth = model.infer(transform(image), f_px=f_px)["depth"]  # meters, (H, W)
print("Depth shape:", depth.shape)
print("Depth values (meters):")
print(depth)

print("Minimum depth:", depth.min().item(), "meters")
print("Maximum depth:", depth.max().item(), "meters")
# Normalize depth values for visualization
depth_np = depth.detach().cpu().numpy()

depth_normalized = (
    (depth_np - depth_np.min()) /
    (depth_np.max() - depth_np.min() + 1e-8) * 255
).astype(np.uint8)

# Save depth map
Image.fromarray(depth_normalized).save("UAV_Depth_Output.png")

print("Depth map saved as UAV_Depth_Output.png")


# Save actual depth values
np.save("UAV_Depth_Meters.npy", depth_np)

# Print depth at image center
h, w = depth_np.shape
center_depth = depth_np[h // 2, w // 2]

print("Center depth:", center_depth, "meters")

# Print depth statistics
print("Minimum:", np.min(depth_np), "meters")
print("Maximum:", np.max(depth_np), "meters")
print("Mean:", np.mean(depth_np), "meters")
