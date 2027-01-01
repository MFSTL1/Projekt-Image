#!/usr/bin/env python3
"""
Classical image-processing experiments for PCB defect candidate detection.

Input datasets:
  dependent:   dataset/dependent/imagesLightDependent/images/test
  independent: dataset/independent/PCBData (recursive; e.g. group12100/12100/*.jpg)

Outputs:
  results/dependent/<method>/
  results/independent/<method>/
  results/<dataset>/summary.csv

Install:
  pip install opencv-python numpy pandas

Run:
  python pcb_defect_methods.py

These methods generate candidate regions/features, not ground-truth defect
classifications. Tune the parameters for the camera, board design and image set.
"""

from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_fill_holes
from skimage.morphology import medial_axis
import csv
import re

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEPENDENT_DIR = Path("dataset/dependent/imagesLightDependent/images/test")
INDEPENDENT_DIR = Path("dataset/independent/PCBData")
RESULTS_DIR = Path("results")

IMAGE_EXTENSIONS = {".jpg", ".jpeg"}

# Ignore tiny connected components when reporting segmentation candidates.
MIN_COMPONENT_AREA = 12

# Morphological kernel size. An odd value is recommended.
MORPH_KERNEL_SIZE = 3

# Set to True to also save intermediate masks (can create many files).
SAVE_INTERMEDIATE_MASKS = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_stem(path: Path, root: Path) -> str:
    """Create a unique, readable output name from a relative image path."""
    relative = path.relative_to(root).with_suffix("")
    name = "__".join(relative.parts)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return name[:180]


def read_image(path: Path):
    try:
        pil_image = Image.open(path).convert("RGB")
        rgb_array = np.array(pil_image)
        return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    except Exception as e:
        print(f"[WARN] Could not read {path}: {e}")
        return None


def write_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    if image is None:
        return

    if len(image.shape) == 2:
        Image.fromarray(image.astype(np.uint8)).save(path)
    else:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb_image).save(path)


def normalize_u8(image):
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def illumination_normalize(gray):
    """
    Reduce slow illumination variation using a large-scale background estimate.
    This is especially useful for the light-dependent RGB dataset.
    """
    sigma = max(15, int(min(gray.shape[:2]) / 12))
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    corrected = cv2.divide(gray, np.maximum(background, 1), scale=128)
    return normalize_u8(corrected)


def save_components(mask, overlay, output_dir, stem, method):

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        connectivity=8
    )

    filtered = np.zeros_like(mask)

    kept = 0
    total_area = 0

    for label in range(1, count):

        x, y, w, h, area = stats[label]

        if area >= MIN_COMPONENT_AREA:

            filtered[labels == label] = 255

            kept += 1
            total_area += int(area)

            # Draw rectangles only on the optional visualization
            cv2.rectangle(
                overlay,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

    # Always save the filtered binary segmentation
    write_image(
        output_dir / f"{stem}_{method}_mask.png",
        filtered
    )

    # Save rectangle visualization only when requested
    if SAVE_INTERMEDIATE_MASKS:
        write_image(
            output_dir / f"{stem}_{method}_overlay.jpg",
            overlay
        )

    return kept, total_area


#Searching for corners and key points of the image

def run_harris(gray, color, output_dir, stem):
    response = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)
    response = cv2.dilate(response, None)
    threshold = 0.01 * response.max() if response.max() > 0 else 0
    ys, xs = np.where(response > threshold)

    vis = color.copy()
    for x, y in zip(xs, ys):
        cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 255), -1)

    write_image(output_dir / f"{stem}_harris.jpg", vis)
    return {"harris_points": int(len(xs))}


def run_sift(gray, color, output_dir, stem):

    if hasattr(cv2, "SIFT_create"):

        sift = cv2.SIFT_create()

        keypoints = sift.detect(gray, None)

        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        for kp in keypoints:
            x, y = map(int, kp.pt)
            cv2.circle(vis, (x, y), 2, (0, 255, 0), -1)

        write_image(output_dir / f"{stem}_sift.png", vis)

        return {
            "sift_keypoints": int(len(keypoints))
        }

    print("[WARN] SIFT unavailable in this OpenCV build.")

    return {
        "sift_keypoints": ""
    }


#image segmentation by thresholding with Otsu algorithm

def run_thresholding_and_histogram(
    gray, color, output_dir, histogram_dir, stem
):

    results = {}

    # ------------------------------------------------
    # 1. Histogram calculation
    # ------------------------------------------------

    hist = cv2.calcHist(
        [gray], [0], None, [256], [0, 256]
    ).flatten()

    hist_img = np.zeros((220, 512, 3), dtype=np.uint8)

    normalized_hist = cv2.normalize(
        hist, None, 0, 200, cv2.NORM_MINMAX
    )

    for x in range(256):

        y = int(normalized_hist[x])

        cv2.line(
            hist_img,
            (2 * x, 210),
            (2 * x, 210 - y),
            (220, 220, 220),
            1
        )

    write_image(
    histogram_dir / f"{stem}_grayscale_histogram.png",
    hist_img
    )

    # ------------------------------------------------
    # 2. Otsu thresholding
    # ------------------------------------------------

    otsu_value, otsu_mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    overlay = color.copy()

    n, area = save_components(
        otsu_mask,
        overlay,
        output_dir,
        stem,
        "otsu"
    )

    results["otsu_threshold"] = float(otsu_value)
    results["otsu_regions"] = n
    results["otsu_area"] = area

    # ------------------------------------------------
    # 3. Adaptive thresholding
    # ------------------------------------------------

    block = max(
        3,
        min(51, (min(gray.shape[:2]) // 8) | 1)
    )

    if block >= min(gray.shape[:2]):
        block = max(3, (min(gray.shape[:2]) - 1) | 1)

    adaptive_mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block,
        3
    )

    overlay = color.copy()

    n, area = save_components(
        adaptive_mask,
        overlay,
        output_dir,
        stem,
        "adaptive"
    )

    results["adaptive_regions"] = n
    results["adaptive_area"] = area

    return results


def run_morphology(gray, color, output_dir, stem):

    _, base = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )

    # Morphological transformations

    opening = cv2.morphologyEx(
        base, cv2.MORPH_OPEN, kernel
    )

    closing = cv2.morphologyEx(
        base, cv2.MORPH_CLOSE, kernel
    )

    eroded = cv2.erode(base, kernel)
    boundary = cv2.subtract(base, eroded)

    filled = binary_fill_holes(
        base > 0
    ).astype(np.uint8) * 255

    skeleton = medial_axis(
        base > 0
    ).astype(np.uint8) * 255

    operations = {
        "opening": opening,
        "closing": closing,
        "boundary_extraction": boundary,
        "fill_empty_regions": filled,
        "medial_axis_transformation": skeleton
    }

    results = []

    for name, mask in operations.items():

        # 1. Save the actual morphological result
        write_image(
            output_dir / f"{stem}_morph_{name}.png",
            mask
        )

        # 3. Calculate connected components for analysis
        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                (mask > 0).astype(np.uint8),
                connectivity=8
            )
        )

        valid_components = [
            stats[i]
            for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] >= MIN_COMPONENT_AREA
        ]

        n = len(valid_components)

        area = sum(
            int(component[cv2.CC_STAT_AREA])
            for component in valid_components
        )

        results.append((name, n, area))

    return results



def run_color_histogram_segmentation(color, output_dir, stem):
    """
    For RGB images, segment HSV saturation and value channels independently.
    These are exploratory outputs: printed copper, solder mask and lighting
    can make either channel useful or misleading depending on the board.
    """
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    rows = []
    for channel_name, channel in (("saturation", hsv[:, :, 1]),
                                  ("value", hsv[:, :, 2])):
        _, mask = cv2.threshold(
            channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        overlay = color.copy()
        n, area = save_components(
            mask, overlay, output_dir, stem, f"color_{channel_name}"
        )
        rows.append((channel_name, n, area))
    return rows


# ---------------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------------

def collect_images(root: Path):
    if not root.exists():
        print(f"[WARN] Dataset directory does not exist: {root.resolve()}")
        return []
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def process_dataset(dataset_name: str, root: Path, light_dependent: bool):
    image_paths = collect_images(root)[:50]
    print(f"\n[{dataset_name}] Found {len(image_paths)} JPG image(s) in {root}")

    dataset_out = RESULTS_DIR / dataset_name
    method_dirs = {
        name: dataset_out / name for name in (
            "harris", "sift", "thresholding", "morphology", "histogram"
        )
    }
    for directory in method_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for index, path in enumerate(image_paths, start=1):
        image = read_image(path)
        if image is None:
            continue

        stem = safe_stem(path, root)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # The dependent set has varying lighting; create a corrected grayscale
        # image for the main processing pipeline and preserve original images.
        processing_gray = illumination_normalize(gray) if light_dependent else gray

        print(f"  [{index}/{len(image_paths)}] {path.name}")

        row = {
            "image": str(path.relative_to(root)),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "illumination_normalization": bool(light_dependent),
        }

        row.update(run_harris(processing_gray, image, method_dirs["harris"], stem))
        row.update(run_sift(processing_gray, image, method_dirs["sift"], stem))

        threshold_results = run_thresholding_and_histogram(
            processing_gray,
            image,
            method_dirs["thresholding"],
            method_dirs["histogram"],
            stem
        )
        row.update(threshold_results)

        morphology_results = run_morphology(
            processing_gray, image, method_dirs["morphology"], stem
        )
        for name, n, area in morphology_results:
            row[f"morph_{name}_regions"] = n
            row[f"morph_{name}_area"] = area

        """ row.update(run_histogram_segmentation(
            processing_gray, image, method_dirs["histogram"], stem
        )) """

        if light_dependent:
            color_results = run_color_histogram_segmentation(
                image, method_dirs["histogram"], stem
            )
            for name, n, area in color_results:
                row[f"color_{name}_regions"] = n
                row[f"color_{name}_area"] = area

        summary_rows.append(row)

    summary_path = dataset_out / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_rows:
        fieldnames = list(dict.fromkeys(
            key for row in summary_rows for key in row.keys()
        ))
        with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
    print(f"[{dataset_name}] Results saved to: {dataset_out.resolve()}")


def main():
    process_dataset("dependent", DEPENDENT_DIR, light_dependent=True)
    process_dataset("independent", INDEPENDENT_DIR, light_dependent=False)
    print("\nFinished. Check the separate results/dependent and results/independent folders.")


if __name__ == "__main__":
    main()
