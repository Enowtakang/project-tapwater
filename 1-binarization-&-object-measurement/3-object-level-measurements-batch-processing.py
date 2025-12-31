"""
This script automates the object-level measurements of
        all perfectly binarized image files.

"""

import os
import cv2
import pandas as pd
from skimage import measure
from skimage.color import label2rgb
from skimage.filters import threshold_otsu
import matplotlib.pyplot as plt
from _runtime_var_checks import set_float, set_str

# Define the absolute path to the folder containing
# the binarized images
inputs_dir = set_str("C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/binarized")

# Create a new folder for outputs
output_dir = set_str("C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/batch-image-measurements")
os.makedirs(output_dir, exist_ok=True)

# Pixel-to-micron scale (µm/pixel)
scale = set_float(0.6)

# Loop through all files in results folder
for filename in os.listdir(inputs_dir):
    if filename.lower().endswith((
            ".png", ".jpg", ".jpeg", ".tif", ".bmp")):
        path_img = os.path.join(inputs_dir, filename)
        image = cv2.imread(path_img, 0)

        # Threshold (Otsu) and segmentation
        threshold = threshold_otsu(image)
        thresholded_image = image > threshold

        # Label connected components
        labelled_image = measure.label(
            thresholded_image, connectivity=image.ndim)

        # Overlay labels for visualization
        image_label_overlay = label2rgb(
            labelled_image, image=image, bg_label=0)

        # Compute region properties
        props = measure.regionprops_table(
            labelled_image,
            intensity_image=image,
            properties=['label', 'area', 'equivalent_diameter',
                        'solidity', 'intensity_mean', 'centroid']
        )

        df = pd.DataFrame(props)

        # Convert to micron scale
        df['area_sq_microns'] = df['area'] * (scale ** 2)
        df['equivalent_diameter_microns'] = df['equivalent_diameter'] * scale

        # Build output filenames
        base_name = os.path.splitext(filename)[0]
        csv_path = os.path.join(
            output_dir, f"{base_name}_measurements.csv")
        out_img_path = os.path.join(
            output_dir, f"{base_name}_labelled.png")

        # Save CSV
        df.to_csv(csv_path, index=False)

        # Save annotated image
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(image_label_overlay)

        for _, row in df.iterrows():
            y, x = row['centroid-0'], row['centroid-1']
            ax.text(x, y, str(int(row['label'])), color='black',
                    fontsize=10, weight='bold')

        ax.set_axis_off()
        plt.tight_layout()
        plt.savefig(out_img_path,
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

print(f"Analysis complete. Outputs saved in: {output_dir}")
