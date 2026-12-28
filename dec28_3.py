

from functools import partial

import cv2
import numpy as np
import torch

from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

IMAGE_PATH = "WIN_20261226_18_55_11_Pro.jpg"

DEVICE = torch.device("cpu")

# ==========================================================
# 2. LOAD DEPTHPRO2 MODEL
# ==========================================================

print("Loading DepthPro2 model...")

model = DepthPro2.from_pretrained(
    "apple/DepthPro2-S",
    precision=torch.float32
)

# Download focal length estimator weights
print("Loading focal length estimator...")

weights = hf_hub_download(
    "apple/DepthPro2-focal",
    "model.safetensors"
)

model.fov = FOVEstimator(torch.bfloat16)

model.fov.load_state_dict(
    load_file(weights)
)

model = model.to(DEVICE).eval()

transform = partial(
    to_normalized_tensor,
    device=DEVICE
)

print("Model loaded successfully!")


# ==========================================================
# 3. LOAD INPUT IMAGE
# ==========================================================

print("\nLoading image...")

image, f_px = load_rgb(IMAGE_PATH)

print("Image loaded successfully!")

if f_px is not None:
    print("EXIF focal length:", f_px)
else:
    print("EXIF focal length unavailable; model estimates FOV.")


# ==========================================================
# 4. DEPTH ESTIMATION
# ==========================================================

print("\nEstimating depth...")

with torch.inference_mode():

    prediction = model.infer(
        transform(image),
        f_px=f_px
    )

    depth = prediction["depth"]


# Convert tensor to NumPy
depth_np = depth.detach().cpu().numpy()

print("\nDepth estimation completed!")

print("Depth shape:", depth.shape)

print("Minimum depth:",
      np.min(depth_np), "meters")

print("Maximum depth:",
      np.max(depth_np), "meters")

print("Mean depth:",
      np.mean(depth_np), "meters")


# ==========================================================
# 5. SAVE DEPTH DATA
# ==========================================================

np.save(
    "UAV_Depth_Meters.npy",
    depth_np
)

print("\nActual depth data saved: UAV_Depth_Meters.npy")


# ==========================================================
# 6. GENERATE DEPTH VISUALIZATION
# ==========================================================

depth_normalized = (
    (depth_np - depth_np.min()) /
    (depth_np.max() - depth_np.min() + 1e-8) * 255
).astype(np.uint8)

Image.fromarray(depth_normalized).save(
    "UAV_Depth_Output.png"
)

print("Depth visualization saved: UAV_Depth_Output.png")


# ==========================================================
# 7. PREPARE ORIGINAL IMAGE
# ==========================================================

image_np = np.array(image)

# RGB to BGR
display_image = cv2.cvtColor(
    image_np,
    cv2.COLOR_RGB2BGR
)

h, w = display_image.shape[:2]

# Resize depth if necessary
if depth_np.shape != (h, w):

    depth_np = cv2.resize(
        depth_np,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )


# ==========================================================
# 8. INTERACTIVE AREA SELECTION
# ==========================================================

print("\n========================================")
print("       UAV DISTANCE MEASUREMENT")
print("========================================")

print("Instructions:")
print("1. Select an area using your mouse.")
print("2. Press ENTER or SPACE to confirm.")
print("3. Press ESC to cancel selection.")
print("4. Check the distance in the terminal.")

while True:

    # Select rectangular region
    roi = cv2.selectROI(
        "Select Area - Depth Measurement",
        display_image,
        fromCenter=False,
        showCrosshair=True
    )

    x, y, width, height = roi

    # Exit if selection is cancelled
    if width == 0 or height == 0:
        print("\nSelection cancelled.")
        break

    # ======================================================
    # 9. EXTRACT SELECTED DEPTH VALUES
    # ======================================================

    selected_depth = depth_np[
        y:y + height,
        x:x + width
    ]

    # Remove invalid values
    valid_depth = selected_depth[
        np.isfinite(selected_depth) &
        (selected_depth > 0)
    ]

    if valid_depth.size == 0:
        print("No valid depth values in selected area.")
        continue

    # ======================================================
    # 10. CALCULATE DISTANCE
    # ======================================================

    min_depth = np.min(valid_depth)

    max_depth = np.max(valid_depth)

    mean_depth = np.mean(valid_depth)

    median_depth = np.median(valid_depth)

    # ======================================================
    # 11. DISPLAY RESULTS
    # ======================================================

    print("\n========== DEPTH MEASUREMENT ==========")

    print("Selected X:", x)
    print("Selected Y:", y)

    print("Width:", width, "pixels")
    print("Height:", height, "pixels")

    print("--------------------------------------")

    print("Minimum depth:",
          round(float(min_depth), 3), "meters")

    print("Maximum depth:",
          round(float(max_depth), 3), "meters")

    print("Mean depth:",
          round(float(mean_depth), 3), "meters")

    print("Median depth:",
          round(float(median_depth), 3), "meters")

    print("======================================")

    # ======================================================
    # 12. DRAW SELECTED AREA
    # ======================================================

    result_image = display_image.copy()

    cv2.rectangle(
        result_image,
        (x, y),
        (x + width, y + height),
        (0, 255, 0),
        2
    )

    # Display median distance
    cv2.putText(
        result_image,
        f"Distance: {median_depth:.2f} m",
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Show result
    cv2.imshow(
        "Selected Area Depth",
        result_image
    )

    print("\nPress any key on result window to continue.")
    cv2.waitKey(0)

    cv2.destroyWindow("Selected Area Depth")
#pip install "git+https://github.com/apple-aiml-research/ml-depth-pro-2"

# ==========================================================
# 13. EXIT
# ==========================================================

cv2.destroyAllWindows()

print("\nDepth measurement completed!")
