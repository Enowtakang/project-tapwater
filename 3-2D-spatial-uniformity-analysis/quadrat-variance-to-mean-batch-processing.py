"""
Batch Quadrat variance-to-mean (V/M) analysis for all
    binarized images in a folder.

Saves annotated plots and per-image CSV results in a
    'quadrat-vm-results' folder, plus a summary CSV
    aggregating all images.

Each per-image CSV now includes per-quadrat counts and
    local classifications, followed by overall statistics
    and classification.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from skimage import io, measure
from _runtime_var_checks import set_str, set_int


# Define variables

# folder with original binarized images
input_folder = set_str("C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/binarized")
rows = set_int(6)      # row dimension for the grid
columns = set_int(6)   # column dimension for the grid


# Quadrat V/M analysis function
def quadrat_vm_analysis(
        image_path, n_rows=rows,
        n_cols=columns, output_folder="."):

    # Load image
    img = io.imread(image_path)
    if img.ndim == 3:
        img = img[..., 0]  # convert to grayscale if RGB
    binary = img > 0

    # Label objects and extract centroids
    labels = measure.label(binary)
    regions = measure.regionprops(labels)
    centroids = np.array([r.centroid for r in regions])

    H, W = binary.shape
    row_edges = np.linspace(0, H, n_rows + 1)
    col_edges = np.linspace(0, W, n_cols + 1)

    counts = np.zeros((n_rows, n_cols), dtype=int)

    # Count objects per quadrat
    for y, x in centroids:
        r = np.searchsorted(row_edges, y, side='right') - 1
        c = np.searchsorted(col_edges, x, side='right') - 1
        if 0 <= r < n_rows and 0 <= c < n_cols:
            counts[r, c] += 1

    # Compute statistics
    mean_count = counts.mean()
    var_count = counts.var()
    VM_ratio = var_count / (mean_count + 1e-9)

    if VM_ratio >= 1.05:
        classification = "Clustered"
    elif VM_ratio <= 0.95:
        classification = "Regular"
    else:
        classification = "Poisson-like"

    # Prepare filenames
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    csv_filename = os.path.join(
        output_folder,
        f"{base_name}_quadrat_results.csv")
    fig_filename = os.path.join(
        output_folder,
        f"{base_name}_quadrat_plot.png")

    # Save results to CSV (per-quadrat + overall stats)
    rows_list = []
    for i in range(n_rows):
        for j in range(n_cols):
            local_count = counts[i, j]
            # simple local classification relative to mean
            if local_count > mean_count * 1.1:
                local_class = "Clustered"
            elif local_count < mean_count * 0.9:
                local_class = "Regular"
            else:
                local_class = "Poisson-like"
            rows_list.append({
                "Row": i,
                "Col": j,
                "Count": local_count,
                "Local_Classification": local_class
            })

    results_df = pd.DataFrame(rows_list)

    # Append overall stats as a final row
    overall_row = {
        "Row": "Overall",
        "Col": "",
        "Count": counts.sum(),
        "Local_Classification": classification,
    }
    results_df = pd.concat(
        [results_df, pd.DataFrame([overall_row])],
        ignore_index=True)

    # Add overall stats as separate columns for clarity
    results_df["Mean"] = mean_count
    results_df["Variance"] = var_count
    results_df["V/M"] = VM_ratio

    results_df.to_csv(csv_filename, index=False)

    # Beautify plot (publication style)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
    ax.imshow(binary, cmap="gray")

    # Draw grid
    for r in row_edges:
        ax.axhline(r, color="red", linewidth=0.8, linestyle="--")
    for c in col_edges:
        ax.axvline(c, color="red", linewidth=0.8, linestyle="--")

    # Annotate counts
    for i in range(n_rows):
        for j in range(n_cols):
            y = (row_edges[i] + row_edges[i + 1]) / 2
            x = (col_edges[j] + col_edges[j + 1]) / 2
            ax.text(x, y, str(counts[i, j]),
                    color="yellow", fontsize=10,
                    ha="center", va="center",
                    bbox=dict(facecolor="black", alpha=0.5,
                              boxstyle="round,pad=0.3"))

    # Title and labels
    ax.set_title(
        f"Quadrat Analysis\nV/M={VM_ratio:.2f} → {classification}",
        fontsize=14, fontweight="bold", pad=15)

    ax.set_xlabel("X (pixels)", fontsize=12)
    ax.set_ylabel("Y (pixels)", fontsize=12)

    plt.tight_layout()
    plt.savefig(fig_filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "Image": base_name,
        "Mean": mean_count,
        "Variance": var_count,
        "V/M": VM_ratio,
        "Classification": classification
    }


# Batch processing with summary
def process_folder(input_folder, n_rows=rows, n_cols=columns):
    parent_folder = os.path.dirname(input_folder)
    output_folder = os.path.join(
        parent_folder,
        f"quadrat-vm-results-{rows}-x-{columns}-grid-resolution")
    os.makedirs(output_folder, exist_ok=True)

    summary_records = []

    for fname in os.listdir(input_folder):
        if fname.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tif", ".bmp")):
            image_path = os.path.join(input_folder, fname)
            print(f"Processing {fname}...")
            record = quadrat_vm_analysis(
                image_path, n_rows, n_cols, output_folder)
            summary_records.append(record)

    # Save summary CSV
    if summary_records:
        summary_df = pd.DataFrame(summary_records)
        summary_csv = os.path.join(
            output_folder,
            "_summary_quadrat_results.csv")
        summary_df.to_csv(summary_csv, index=False)
        print(f"Summary saved to {summary_csv}")


# Run
process_folder(input_folder)
