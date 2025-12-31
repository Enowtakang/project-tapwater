"""
This script performs quality control and
                BINARIZATION
    of annotated mask images from Label Studio.
"""

import os
from skimage import io
import numpy as np
from _runtime_var_checks import set_str


"""
Loading and visualizing  PNG mask image for 
        quality inspection
"""
path1 = set_str("C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/annotated/img-1-chained.png")
test_mask_png = io.imread(path1)
# plt.imshow(test_mask_png, cmap='gray')
# plt.show()


"""
Also, loading and visualizing  a NumPy (.npy) file 
        of the same image for inspection 
"""
path2 = set_str("C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/annotated/img-1-chained.npy")
test_mask_npy = np.load(path2)
# plt.imshow(test_mask_npy, cmap='gray')
# plt.show()


"""
The two images above show the same thing when visualized.
Now, if the labeling was perfectly done, we should see
        only two unique pixel values, when we print out
        the unique pixel values - a pixel number for the 
        label,and a pixel number for the background.
If we see any other values, those are impurities, meaning
        the labeling was not perfectly done, and so we 
        have to deal with the impurities (that is why 
        this phase is called Quality Control)
"""
# Both results below would show the same thing

# print(np.unique(test_mask_png))
# print(np.unique(test_mask_npy))


"""
As shown above, the image labeling is not pure.
    Therefore, the image must be binarized. 
    We know that the background (black) has a 
    value of zero, while the labels (white) 
    have a value of 255.
To binarize the image therefore, we set every 
    pixel value above 1, to 255. Or, we can set 
    the value to any other number above zero. 
    What we need is that the image be BINARIZED.  
"""
my_mask = np.where(test_mask_png > 0, 255, test_mask_png)
# print(np.unique(my_mask))

# plt.imshow(my_mask, cmap='gray')
# plt.show()


"""
Now, we have a truly binary image. 
Finally, let us automate the process for multiple classes.
Suppose we had 3 classes: chained, isolated, & elongated.
After annotating, say 100 original images, we would download 300
    images in return, since annotating one original image would
    lead to the generation of 3 images, one per label. 
    
All 300 images would be in same folder. In their filenames,
    one would either find 'chained', 'isolated', or 'elongated'.
    Note: in production, NEVER use label names which overlap,
    e.g., 'chained', and 'unchained'. 
    
    Use COMPLETELY DISTINCT NAMES. 
    
So, below is a code snippet to binarize AND SAVE 
    all 300 images in the folder.
"""
# Input folder containing annotated images
input_folder = "C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/annotated/"
# Output folder for binarized results
output_folder = "C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/binarized/"
# Create folder if not yet exists
os.makedirs(output_folder, exist_ok=True)

label_names = ['chained', 'isolated', 'elongated']

# Iterate through all files in the input folder
for filename in os.listdir(input_folder):
    filepath = os.path.join(input_folder, filename)

    # Skip non-image files
    if not filename.lower().endswith((
            '.png', '.jpg', '.jpeg', '.tif', '.bmp')):
        continue

    # Check which label applies
    for label in label_names:
        if label in filename.lower():
            # Read image
            mask = io.imread(filepath)

            # Binarize: set all nonzero pixels to 255
            bin_mask = np.where(mask > 0, 255, 0).astype(np.uint8)

            # Construct new filename
            # new_filename = f"{label}_binarized_{filename}"
            new_filename = f"{filename}"
            new_filepath = os.path.join(output_folder, new_filename)

            # Save binarized image
            io.imsave(new_filepath, bin_mask)

            print(f"Saved: {new_filename}")
            break



