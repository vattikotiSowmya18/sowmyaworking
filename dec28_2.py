
from functools import partial

import torch
import numpy as np
from PIL import Image

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator

# ==========================================
# 1. Configure CPU
# ==========================================

device = torch.device("cpu")
precision = torch.float32

print("Running model on:", device)

# ==========================================
# 2. Load DepthPro2 model
# ==========================================

model = DepthPro2.from_pretrained(
    "apple/DepthPro2-S",
    precision=precision
)

# ==========================================
# 3. Load FOV estimator
# ==========================================

weights = hf_hub_download(
    "apple/DepthPro2-focal",
    "model.safetensors"
)

model.fov = FOVEstimator(precision)

model.fov.load_state_dict(
    load_file(weights, device="cpu")
)

# Move model to CPU
model = model.to(device).eval()

# ==========================================
# 4. Image transformation
# ==========================================

transform = partial(
    to_normalized_tensor,
    device=device
)

# ==========================================
# 5. Load UAV image
# ==========================================

image, f_px = load_rgb(
    "images (2).jpg"
)

print("Image loaded successfully")
print("Focal length:", f_px)

# ==========================================
# 6. Perform depth estimation
# ==========================================

with torch.inference_mode():

    depth = model.infer(
        transform(image),
        f_px=f_px
    )["depth"]

# ==========================================
# 7. Save depth output
# ==========================================

depth_np = depth.cpu().numpy()

depth_normalized = (
    (depth_np - depth_np.min()) /
    (depth_np.max() - depth_np.min() + 1e-8)
    * 255
).astype(np.uint8)

Image.fromarray(depth_normalized).save(
    "UAV_Depth_Map11.png"
)

print("Depth estimation completed!")
print("Saved as UAV_Depth_Map.png")
