import os
import cv2


# CONFIGURATION

# Minimum contour area to keep (filters out noise)
# Adjust depending on mask resolution (e.g., 200 for 500x500 masks)
MIN_CONTOUR_AREA = 20.0

# Base project directory
BASE_DIR = r"C:/Users/HP/PycharmProjects/cv-uqtr-2026/data2"

# Input (masks) and output (labels) directories
MASKS_DIR = os.path.join(BASE_DIR, "masks")
LABELS_DIR = os.path.join(BASE_DIR, "labels")

# -------------------------------------------------------------------
# Processing loop
# -------------------------------------------------------------------

for split in ["train", "val"]:
    split_mask_dir = os.path.join(MASKS_DIR, split)
    split_label_dir = os.path.join(LABELS_DIR, split)

    # Ensure output subfolder exists
    os.makedirs(split_label_dir, exist_ok=True)

    # Process each mask image in the current split
    for filename in os.listdir(split_mask_dir):
        image_path = os.path.join(split_mask_dir, filename)

        # Read mask in grayscale
        mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Skipping {filename}: could not read image.")
            continue

        # Binarize mask (values 0 or 255)
        _, mask = cv2.threshold(
            mask, 1, 255, cv2.THRESH_BINARY)

        # Get image dimensions
        H, W = mask.shape

        # Find contours of objects in mask
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        polygons = []
        for cnt in contours:
            # Keep only contours larger than threshold
            if cv2.contourArea(cnt) > MIN_CONTOUR_AREA:
                polygon = []
                for point in cnt:
                    x, y = point[0]  # cv2 returns [[x,y]]
                    # Normalize coordinates to [0,1] for YOLO format
                    polygon.append(x / W)
                    polygon.append(y / H)
                polygons.append(polygon)

        # Output file path (same name as input, but .txt)
        stem, _ = os.path.splitext(filename)
        output_file = os.path.join(split_label_dir, stem + ".txt")

        # Write polygons to YOLOv8 label file
        with open(output_file, "w") as f:
            for polygon in polygons:
                # Each polygon starts with class id
                # (0 here, since only "fish")
                line = "0 " + " ".join(f"{p:.6f}" for p in polygon)
                f.write(line + "\n")

        print(f"Processed {filename} -> {output_file}")
