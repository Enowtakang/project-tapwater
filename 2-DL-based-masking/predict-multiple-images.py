from ultralytics import YOLO
import cv2
import os
import numpy as np
from _runtime_var_checks import set_str


# Define paths
model_path = set_str(
    r"C:\Users\HP\PycharmProjects\cv-uqtr-2026\yolocv\runs\segment\train7\weights\best.pt"
)
input_folder = set_str(
    r"C:\Users\HP\PycharmProjects\cv-uqtr-2026\data2\images\val"
)
output_folder = set_str(
    r"C:\Users\HP\PycharmProjects\cv-uqtr-2026\data2\segmentation-Model-Predictions"
)

# Create output folder if it does not exist
os.makedirs(output_folder, exist_ok=True)

# Load YOLO segmentation model
model = YOLO(model_path)

# Iterate over all images in folder
for filename in os.listdir(input_folder):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not read {filename}, skipping...")
        continue

    # Keep only height and width, ignore channels.
    # Alternatively, use:  H, W, _ = image.shape
    H, W = image.shape[:2]

    # Run prediction
    results = model(image)

    # Initialize a blank combined mask
    combined_mask = np.zeros((H, W), dtype=np.uint8)
    any_mask = False

    # Collect all masks and merge them
    for result in results:
        if result.masks is None or result.masks.data is None:
            print(f"No masks found for {filename}")
            continue

        for idx, mask_tensor in enumerate(result.masks.data):
            mask = mask_tensor.detach().cpu().numpy()  # move to CPU
            mask = (mask * 255).astype(np.uint8)

            # Resize to original image size
            # (cv2 expects (width, height))
            mask_resized = cv2.resize(
                mask, (W, H),
                interpolation=cv2.INTER_NEAREST)

            # Combine (union) with existing mask
            combined_mask = cv2.bitwise_or(
                combined_mask, mask_resized)
            any_mask = True

    # Construct output filename with "_mask"
    base_name, ext = os.path.splitext(filename)
    output_name = f"{base_name}_mask{ext}"
    output_path = os.path.join(output_folder, output_name)

    # Binarize to strict 0/255
    _, combined_mask_bin = cv2.threshold(
        combined_mask, 127, 255, cv2.THRESH_BINARY)

    # Save the combined mask
    cv2.imwrite(output_path, combined_mask_bin)

    if any_mask:
        print(f"Saved combined mask: {output_path}")
    else:
        print(f"No masks predicted for {filename}. Blank mask saved: {output_path}")
