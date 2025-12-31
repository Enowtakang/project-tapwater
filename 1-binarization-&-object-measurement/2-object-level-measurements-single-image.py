"""
This script takes a perfectly binarized image and
    performs object-level measurements.
"""

import os
import cv2
import pandas as pd
from skimage import measure
from skimage.color import label2rgb
from skimage.filters import threshold_otsu
import matplotlib.pyplot as plt
from _runtime_var_checks import set_str, set_float


# Load image (already binarized or grayscale)
path_img = set_str("C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/binarized/img-1-isolated.png")
image = cv2.imread(path_img, 0)

# Extract directory and base filename (without extension)
img_dir = os.path.dirname(path_img)
img_base = os.path.splitext(os.path.basename(path_img))[0]

# Declare output directory
output_folder = "C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/single-image-measurements/"
# Create folder if not yet exists
os.makedirs(output_folder, exist_ok=True)

# Pixel-to-micron scale (µm/pixel)
scale = set_float(0.6)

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

# Save measurements CSV in same folder with same base name
csv_path = os.path.join(output_folder, f"{img_base}_measurements.csv")
df.to_csv(csv_path, index=False)

# Plot overlay with label annotations
fig, ax = plt.subplots(figsize=(10, 6))
ax.imshow(image_label_overlay)

for _, row in df.iterrows():
    y, x = row['centroid-0'], row['centroid-1']
    ax.text(x, y, str(int(row['label'])),
            color='black', fontsize=10, weight='bold')

ax.set_axis_off()
plt.tight_layout()

# Save annotated image in same folder with same base name
out_img_path = os.path.join(output_folder, f"{img_base}_labelled.png")
plt.savefig(out_img_path, dpi=300, bbox_inches='tight')
# plt.show()
