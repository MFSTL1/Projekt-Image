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

def save_histogram(image, output_path, title, threshold=None):
    """
    Save a histogram of an 8-bit grayscale image.
    Optionally mark a threshold with a red vertical line.
    """

    hist = cv2.calcHist(
        [image], [0], None, [256], [0, 256]
    ).flatten()

    hist = cv2.normalize(
        hist, None, 0, 200, cv2.NORM_MINMAX
    )

    hist_img = np.zeros((300, 512, 3), dtype=np.uint8)

    # Draw histogram
    for x in range(256):
        y = int(hist[x])

        cv2.line(
            hist_img,
            (2 * x, 260),
            (2 * x, 260 - y),
            (220, 220, 220),
            1
        )

    # Mark threshold, if provided
    if threshold is not None:
        x = int(threshold * 2)

        cv2.line(
            hist_img,
            (x, 45),
            (x, 260),
            (0, 0, 255),
            2
        )

        cv2.putText(
            hist_img,
            f"Threshold: {threshold:.1f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            1
        )

    cv2.putText(
        hist_img,
        title,
        (10, 290),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    write_image(output_path, hist_img)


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

def run_thresholding(
    gray, color, output_dir, stem
):

    results = {}



    # ------------------------------------------------
    # 2. Otsu thresholding
    # ------------------------------------------------

    otsu_value, otsu_mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    save_histogram(
    gray,
    output_dir / f"{stem}_otsu_histogram.png",
    "Otsu threshold histogram",
    threshold=otsu_value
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

    # Calculate the local threshold values used by adaptive thresholding
    local_thresholds = cv2.GaussianBlur(
        gray,
        (block, block),
        0
    ).astype(np.float32) - 3

    local_thresholds = np.clip(
        local_thresholds, 0, 255
    ).astype(np.uint8)

    save_histogram(
        local_thresholds,
        output_dir / f"{stem}_adaptive_histogram.png",
        "Adaptive threshold - local threshold distribution"
    )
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


def process_dataset(dataset_name: str, root: Path, light_dependent: bool, number_of_images: int):
    image_paths = collect_images(root)[:number_of_images]
    print(f"\n[{dataset_name}] Found {len(image_paths)} JPG image(s) in {root}")

    dataset_out = RESULTS_DIR / dataset_name
    method_dirs = {
        name: dataset_out / name for name in (
            "harris", "sift", "thresholding", "morphology"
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

        threshold_results = run_thresholding(
            processing_gray,
            image,
            method_dirs["thresholding"],
            stem
        )
        row.update(threshold_results)

        morphology_results = run_morphology(
            processing_gray, image, method_dirs["morphology"], stem
        )
        for name, n, area in morphology_results:
            row[f"morph_{name}_regions"] = n
            row[f"morph_{name}_area"] = area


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
    N_of_img = 30
    process_dataset("dependent", DEPENDENT_DIR, light_dependent=True, number_of_images=N_of_img)
    process_dataset("independent", INDEPENDENT_DIR, light_dependent=False, number_of_images=N_of_img)
    print("\nFinished. Check the separate results/dependent and results/independent folders.")


if __name__ == "__main__":
    main()
