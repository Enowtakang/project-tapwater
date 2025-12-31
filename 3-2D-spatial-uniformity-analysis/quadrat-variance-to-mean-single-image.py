"""
Compute Quadrat variance-to-mean (V/M) for a binarized image.
Save annotated plot and CSV results in current working directory.
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from skimage import io, measure
from _runtime_var_checks import set_str, set_float, set_int


# Define variables
file_path = set_str("C:/Users/HP/PycharmProjects/cv-uqtr-2026/data/binarized/img-1-chained.png")
rows = set_int(6)   # row dimension for the grid
columns = set_int(6)    # column dimension for the grid
filename_csv = set_str("quadrat_results.csv")   # output CSV filename
filename_fig = set_str("quadrat_plot.png")  # output figure filename


# Quadrat V/M analysis function
def quadrat_vm_analysis(
        image_path=file_path,
        n_rows=rows,
        n_cols=columns,
        csv_filename=filename_csv,
        fig_filename=filename_fig):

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

    # Save results to CSV
    rows = []
    for i in range(n_rows):
        for j in range(n_cols):
            rows.append({"Row": i, "Col": j, "Count": counts[i, j]})

    results_df = pd.DataFrame(rows)
    results_df["Mean"] = mean_count
    results_df["Variance"] = var_count
    results_df["V/M"] = VM_ratio
    results_df["Classification"] = classification
    results_df.to_csv(csv_filename, index=False)

    # Beautify plot (publication style)
    plt.style.use("seaborn-v0_8-whitegrid")  # <-- FIXED: valid built-in style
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
                    bbox=dict(
                        facecolor="black",
                        alpha=0.5,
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

    return VM_ratio, classification, results_df


# Example usage:
# VM_ratio, classification, df = quadrat_vm_analysis("binarized_image.png", n_rows=6, n_cols=6)

quadrat_vm_analysis()
