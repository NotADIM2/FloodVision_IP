"""
FloodVision: Image Processing Module
=====================================
Core satellite and aerial image processing operations for:
1. Flood damage change detection between temporal captures.
2. Cloud & cloud shadow detection using multi-criteria optical physics.
3. Responsible cloud removal via temporal clear-sky reference observation.
4. Masked flood analysis that excludes cloud-obscured pixels from statistics.

All operations implemented using deterministic OpenCV and NumPy.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any, List, Optional


def prepare_images(
    img_before: np.ndarray,
    img_after: np.ndarray,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Ensures both images share identical dimensions and 3-channel RGB format.

    Args:
        img_before: Input before-flood image (RGB format).
        img_after: Input after-flood image (RGB format).
        target_width: Optional target width in pixels.
        target_height: Optional target height in pixels.

    Returns:
        Tuple of (resized_before, resized_after, metadata_dict)
    """
    if img_before is None or img_after is None:
        raise ValueError("Both before and after images must be provided.")

    def standardize_channels(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        elif img.shape[2] == 1:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return img

    b_std = standardize_channels(img_before)
    a_std = standardize_channels(img_after)

    orig_b_shape = (b_std.shape[1], b_std.shape[0])  # (width, height)
    orig_a_shape = (a_std.shape[1], a_std.shape[0])

    aspect_b = orig_b_shape[0] / max(1, orig_b_shape[1])
    aspect_a = orig_a_shape[0] / max(1, orig_a_shape[1])
    aspect_discrepancy = abs(aspect_b - aspect_a) / max(0.001, aspect_b)

    # Determine processing dimensions
    if target_width is not None and target_height is not None:
        common_w, common_h = target_width, target_height
    else:
        # Match to the dimensions of the before-image by default
        common_w, common_h = orig_b_shape[0], orig_b_shape[1]

    # Resize using bilinear interpolation
    b_proc = cv2.resize(b_std, (common_w, common_h), interpolation=cv2.INTER_LINEAR)
    a_proc = cv2.resize(a_std, (common_w, common_h), interpolation=cv2.INTER_LINEAR)

    meta = {
        "original_before_size": orig_b_shape,
        "original_after_size": orig_a_shape,
        "processed_size": (common_w, common_h),
        "aspect_ratio_before": round(aspect_b, 3),
        "aspect_ratio_after": round(aspect_a, 3),
        "aspect_discrepancy_pct": round(aspect_discrepancy * 100, 2),
        "aspect_warning": aspect_discrepancy > 0.05,
        "total_pixels": common_w * common_h,
    }

    return b_proc, a_proc, meta


def align_images_feature_based(
    img_reference: np.ndarray,
    img_to_align: np.ndarray,
    max_features: int = 1500,
    match_ratio: float = 0.75,
    ransac_reproj_threshold: float = 4.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Aligns img_to_align to img_reference using ORB feature detection,
    descriptor matching with Lowe's ratio test, and RANSAC homography.
    """
    ref_gray = compute_grayscale(img_reference)
    align_gray = compute_grayscale(img_to_align)

    orb = cv2.ORB_create(nfeatures=max_features)
    kp_ref, desc_ref = orb.detectAndCompute(ref_gray, None)
    kp_align, desc_align = orb.detectAndCompute(align_gray, None)

    meta: Dict[str, Any] = {
        "success": False,
        "keypoints_reference": len(kp_ref) if kp_ref else 0,
        "keypoints_to_align": len(kp_align) if kp_align else 0,
        "good_matches": 0,
        "inliers": 0,
        "message": "",
    }

    if desc_ref is None or desc_align is None or len(kp_ref) < 10 or len(kp_align) < 10:
        meta["message"] = "Insufficient visual features detected for automatic geometric alignment."
        return img_to_align, meta

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(desc_align, desc_ref, k=2)

    good_matches = []
    for match_pair in raw_matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < match_ratio * n.distance:
                good_matches.append(m)

    meta["good_matches"] = len(good_matches)

    if len(good_matches) < 8:
        meta["message"] = f"Too few reliable matches found ({len(good_matches)}/8 minimum needed). Using unwarped image."
        return img_to_align, meta

    pts_align = np.float32([kp_align[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_ref = np.float32([kp_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        pts_align, pts_ref, cv2.RANSAC, ransac_reproj_threshold
    )

    if homography is None:
        meta["message"] = "Homography estimation failed to converge under RANSAC."
        return img_to_align, meta

    inlier_count = int(np.sum(inlier_mask)) if inlier_mask is not None else 0
    meta["inliers"] = inlier_count

    if inlier_count < 6:
        meta["message"] = f"Low geometric consensus ({inlier_count} inliers). Retaining unwarped image to prevent extreme distortion."
        return img_to_align, meta

    h, w = img_reference.shape[:2]
    aligned = cv2.warpPerspective(img_to_align, homography, (w, h), flags=cv2.INTER_LINEAR)

    meta["success"] = True
    meta["homography"] = homography.tolist()
    meta["message"] = f"Successfully aligned images using {inlier_count} geometric consensus inliers."
    return aligned, meta


def compute_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """
    Converts RGB image to single-channel 8-bit grayscale using standard
    luminance weighting: Y = 0.299*R + 0.587*G + 0.114*B.
    """
    if image_rgb.ndim == 2:
        return image_rgb.copy()
    if image_rgb.shape[2] == 4:
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def compute_difference(gray1: np.ndarray, gray2: np.ndarray) -> np.ndarray:
    """
    Computes absolute pixel-wise difference: D(x, y) = |I_before(x, y) - I_after(x, y)|.
    """
    if gray1.shape != gray2.shape:
        raise ValueError(f"Shape mismatch: gray1 {gray1.shape} vs gray2 {gray2.shape}")
    return cv2.absdiff(gray1, gray2)


def apply_threshold(
    diff_image: np.ndarray,
    threshold_value: int = 40,
    use_otsu: bool = False,
) -> Tuple[np.ndarray, int]:
    """
    Applies binary thresholding to isolate candidate changed pixels.
    T(x, y) = 255 if diff(x, y) > threshold else 0.
    """
    clamped_thresh = max(1, min(254, int(threshold_value)))

    if use_otsu:
        effective_thresh, binary_mask = cv2.threshold(
            diff_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary_mask, int(effective_thresh)
    else:
        _, binary_mask = cv2.threshold(
            diff_image, clamped_thresh, 255, cv2.THRESH_BINARY
        )
        return binary_mask, clamped_thresh


def apply_morphology(
    binary_mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    open_iterations: int = 1,
    close_iterations: int = 1,
) -> np.ndarray:
    """
    Applies morphological filtering:
    1. Opening (Erosion followed by Dilation) to remove salt/isolated noise pixels.
    2. Closing (Dilation followed by Erosion) to fill internal holes and bridge disjoint segments.
    """
    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1

    shape_map = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    morph_shape = shape_map.get(kernel_shape.lower(), cv2.MORPH_ELLIPSE)
    kernel = cv2.getStructuringElement(morph_shape, (k, k))

    cleaned = binary_mask.copy()

    if open_iterations > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=open_iterations)

    if close_iterations > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=close_iterations)

    return cleaned


def filter_contours(
    binary_mask: np.ndarray,
    min_area: int = 100,
    max_area: Optional[int] = None,
) -> Tuple[np.ndarray, List[np.ndarray], List[Dict[str, Any]]]:
    """
    Detects external contours and filters out regions smaller than min_area pixels.
    Produces a refined mask containing only significant candidate regions.
    """
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    filtered_mask = np.zeros_like(binary_mask)
    valid_contours: List[np.ndarray] = []
    region_metadata: List[Dict[str, Any]] = []

    for idx, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue

        valid_contours.append(cnt)
        x, y, w, h = cv2.boundingRect(cnt)

        moments = cv2.moments(cnt)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx, cy = x + w // 2, y + h // 2

        region_metadata.append({
            "region_id": len(valid_contours),
            "area_pixels": int(area),
            "bbox": (int(x), int(y), int(w), int(h)),
            "centroid": (int(cx), int(cy)),
            "perimeter": round(cv2.arcLength(cnt, True), 2),
        })

    if valid_contours:
        cv2.drawContours(filtered_mask, valid_contours, -1, 255, thickness=cv2.FILLED)

    if valid_contours and region_metadata:
        combined = sorted(
            zip(valid_contours, region_metadata),
            key=lambda pair: pair[1]["area_pixels"],
            reverse=True,
        )
        valid_contours = [c for c, _ in combined]
        region_metadata = [r for _, r in combined]
        for i, r in enumerate(region_metadata):
            r["region_id"] = i + 1

    return filtered_mask, valid_contours, region_metadata


def generate_color_map(
    diff_image: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Creates an intuitive pseudo-color heatmap from difference magnitude.
    """
    diff_norm = cv2.normalize(diff_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    heatmap_bgr = cv2.applyColorMap(diff_norm, colormap)
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)


def generate_overlay(
    base_image: np.ndarray,
    binary_mask: np.ndarray,
    contours: Optional[List[np.ndarray]] = None,
    color_rgb: Tuple[int, int, int] = (0, 190, 255),
    alpha: float = 0.45,
    draw_boxes: bool = True,
    draw_outlines: bool = True,
    cloud_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Blends a high-visibility translucent colored mask over base image.
    Optionally illustrates cloud-obscured regions with a distinct neutral pattern.
    """
    overlay = base_image.copy()

    # Ensure binary_mask is 2D and matches base_image shape
    if binary_mask.ndim == 3:
        binary_mask = cv2.cvtColor(binary_mask, cv2.COLOR_RGB2GRAY)
    if binary_mask.shape[:2] != base_image.shape[:2]:
        binary_mask = cv2.resize(
            binary_mask, (base_image.shape[1], base_image.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    # Create solid color layer where mask is active
    color_layer = np.zeros_like(base_image)
    color_layer[:] = color_rgb

    # Apply alpha blending on candidate flood change pixels
    mask_indices = binary_mask > 0
    if mask_indices.any():
        overlay[mask_indices] = cv2.addWeighted(
            base_image[mask_indices], 1.0 - alpha,
            color_layer[mask_indices], alpha,
            0
        )

    # If cloud mask provided, visually shade cloud-obscured areas in neutral translucent purple/gray
    if cloud_mask is not None:
        if cloud_mask.ndim == 3:
            cloud_mask = cv2.cvtColor(cloud_mask, cv2.COLOR_RGB2GRAY)
        if cloud_mask.shape[:2] != base_image.shape[:2]:
            cloud_mask = cv2.resize(
                cloud_mask, (base_image.shape[1], base_image.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        cloud_indices = cloud_mask > 0
        cloud_tint = np.zeros_like(base_image)
        cloud_tint[:] = (180, 180, 200)  # Pale cloud haze
        overlay[cloud_indices] = cv2.addWeighted(
            base_image[cloud_indices], 0.6,
            cloud_tint[cloud_indices], 0.4,
            0
        )

    # Draw crisp region outlines with consistent hue
    if draw_outlines and contours:
        outline_color = (
            min(255, int(color_rgb[0] * 1.1) + 30),
            min(255, int(color_rgb[1] * 1.1) + 30),
            min(255, int(color_rgb[2] * 1.1) + 30),
        )
        cv2.drawContours(overlay, contours, -1, outline_color, thickness=2)

    # Draw bounding boxes and region labels
    if draw_boxes and contours:
        for idx, cnt in enumerate(contours):
            x, y, bw, bh = cv2.boundingRect(cnt)
            box_color = (255, 220, 0)
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), box_color, 1)

            if idx < 15 and bw > 15 and bh > 15:
                label = f"#{idx + 1}"
                font_scale = 0.4
                font_thick = 1
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
                cv2.rectangle(overlay, (x, max(0, y - th - 4)), (x + tw + 4, max(th + 4, y)), (20, 20, 30), -1)
                cv2.putText(
                    overlay, label, (x + 2, max(th, y - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA
                )

    return overlay


def calculate_change_statistics(
    binary_mask: np.ndarray,
    region_metadata: Optional[List[Dict[str, Any]]] = None,
    cloud_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes rigorous pixel-based statistics from the final processed mask.
    When cloud_mask is supplied, cloud-obscured pixels are excluded from valid comparison area!

    Args:
        binary_mask: Cleaned 2D uint8 binary mask.
        region_metadata: Metadata list returned by filter_contours.
        cloud_mask: Optional uint8 mask of cloud/shadow regions (255 where obscured).

    Returns:
        Dictionary of calculated statistical metrics.
    """
    total_pixels = binary_mask.size

    if cloud_mask is not None:
        if cloud_mask.ndim == 3:
            cloud_mask = cv2.cvtColor(cloud_mask, cv2.COLOR_RGB2GRAY)
        if cloud_mask.shape != binary_mask.shape:
            cloud_mask = cv2.resize(
                cloud_mask, (binary_mask.shape[1], binary_mask.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        cloud_pixels = int(np.count_nonzero(cloud_mask > 0))
        valid_pixels = total_pixels - cloud_pixels
        # Inundation changes only count within valid non-cloud regions
        valid_change_mask = cv2.bitwise_and(binary_mask, cv2.bitwise_not(cloud_mask))
        changed_pixels = int(np.count_nonzero(valid_change_mask))
    else:
        cloud_pixels = 0
        valid_pixels = total_pixels
        changed_pixels = int(np.count_nonzero(binary_mask))

    unchanged_pixels = valid_pixels - changed_pixels
    changed_percentage = (changed_pixels / max(1, valid_pixels)) * 100.0
    cloud_percentage = (cloud_pixels / max(1, total_pixels)) * 100.0
    valid_percentage = (valid_pixels / max(1, total_pixels)) * 100.0

    num_regions = len(region_metadata) if region_metadata is not None else 0
    areas = [r["area_pixels"] for r in (region_metadata or [])]

    largest_region_area = max(areas) if areas else 0
    avg_region_area = float(np.mean(areas)) if areas else 0.0
    median_region_area = float(np.median(areas)) if areas else 0.0

    return {
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "valid_percentage": round(valid_percentage, 2),
        "cloud_pixels": cloud_pixels,
        "cloud_percentage": round(cloud_percentage, 2),
        "changed_pixels": changed_pixels,
        "unchanged_pixels": unchanged_pixels,
        "changed_percentage": round(changed_percentage, 2),
        "number_of_regions": num_regions,
        "largest_region_pixels": largest_region_area,
        "average_region_pixels": round(avg_region_area, 1),
        "median_region_pixels": round(median_region_area, 1),
        "cloud_mask_applied": cloud_mask is not None and cloud_pixels > 0,
    }


def evaluate_against_reference(
    predicted_mask: np.ndarray,
    reference_mask: np.ndarray,
) -> Dict[str, Any]:
    """
    Computes scientific validation metrics when a ground-truth reference mask is available.
    """
    if predicted_mask.ndim == 3:
        predicted_mask = cv2.cvtColor(predicted_mask, cv2.COLOR_RGB2GRAY)
    if reference_mask.ndim == 3:
        reference_mask = cv2.cvtColor(reference_mask, cv2.COLOR_RGB2GRAY)

    if predicted_mask.shape != reference_mask.shape:
        reference_mask = cv2.resize(
            reference_mask,
            (predicted_mask.shape[1], predicted_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    pred = (predicted_mask > 0).astype(bool)
    ref = (reference_mask > 0).astype(bool)

    tp = int(np.logical_and(pred, ref).sum())
    fp = int(np.logical_and(pred, np.logical_not(ref)).sum())
    fn = int(np.logical_and(np.logical_not(pred), ref).sum())
    tn = int(np.logical_and(np.logical_not(pred), np.logical_not(ref)).sum())

    total = tp + fp + fn + tn
    precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    iou = tp / max(1, tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / max(1, total) if total > 0 else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "iou_jaccard": round(iou, 4),
        "f1_dice": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


# ==============================================================================
# CLOUD & SHADOW DETECTION AND REMOVAL PIPELINE
# ==============================================================================

def detect_clouds_and_shadows(
    image_rgb: np.ndarray,
    brightness_threshold: int = 185,
    max_saturation_threshold: int = 70,
    min_channel_threshold: int = 145,
    detect_shadows: bool = True,
    shadow_brightness_threshold: int = 55,
    shadow_relative_darkness: float = 0.6,
    morph_kernel_size: int = 5,
) -> Dict[str, Any]:
    """
    Detects cloud formations and associated cloud shadows in optical satellite/aerial imagery.

    Physics-based optical criteria:
    - Clouds are characteristically bright across all visible bands (R, G, B) with high
      luminance and low chroma/saturation (white or pale grey).
    - In HSV space: V >= brightness_threshold AND S <= max_saturation_threshold AND min(R,G,B) >= min_channel_threshold.
    - Cloud shadows are dark patches near clouds: V at most shadow_brightness_threshold, or
      shadow_relative_darkness times the median brightness of the clear scene if that is higher.
      Blue-dominant pixels are left out, since dark water is not a shadow.

    Returns:
        dict containing:
        - 'cloud_mask': uint8 binary mask (255 for cloud, 0 for clear)
        - 'shadow_mask': uint8 binary mask (255 for shadow, 0 for clear)
        - 'obscured_mask': uint8 combined mask (cloud | shadow)
        - 'cloud_percentage': percentage of image obscured by clouds
        - 'shadow_percentage': percentage of image obscured by shadows
        - 'total_obscured_percentage': total percentage unusable for direct optical analysis
        - 'cloud_pixels', 'shadow_pixels', 'total_pixels'
    """
    if image_rgb.ndim == 2:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    elif image_rgb.shape[2] == 4:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2RGB)

    h, w = image_rgb.shape[:2]
    total_pixels = h * w

    # Convert to HSV color space
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    min_rgb = np.min(image_rgb, axis=2)

    # 1. Cloud Mask Criteria
    raw_cloud = (
        (val >= brightness_threshold) &
        (sat <= max_saturation_threshold) &
        (min_rgb >= min_channel_threshold)
    ).astype(np.uint8) * 255

    # Clean cloud mask with morphological opening (remove tiny bright specks) and closing
    k = max(3, int(morph_kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    cloud_clean = cv2.morphologyEx(raw_cloud, cv2.MORPH_OPEN, kernel, iterations=1)
    cloud_clean = cv2.morphologyEx(cloud_clean, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Slight dilation to cover semitransparent thin cloud fringes
    cloud_mask = cv2.dilate(cloud_clean, kernel, iterations=1)

    # 2. Shadow Mask Criteria
    shadow_mask = np.zeros((h, w), dtype=np.uint8)
    cloud_count = int(np.count_nonzero(cloud_mask))
    if detect_shadows and 0 < cloud_count < total_pixels:
        # Shadows are dark relative to this scene's clear ground, not part of the cloud, and not water
        shadow_cut = max(shadow_brightness_threshold, shadow_relative_darkness * float(np.median(val[cloud_mask == 0])))
        r, g, b = (image_rgb[:, :, i].astype(np.int16) for i in range(3))
        watery = (b > g) & (b > r)
        raw_shadow = (
            (val <= shadow_cut) &
            (cloud_mask == 0) &
            ~watery
        ).astype(np.uint8) * 255

        # A shadow falls within a distance that grows with the cloud's size
        reach = int(np.clip(0.15 * np.sqrt(cloud_count), 12, 0.08 * max(h, w)))
        reach_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        cloud_vicinity = cv2.dilate(cloud_mask, reach_kernel)
        raw_shadow = cv2.bitwise_and(raw_shadow, cloud_vicinity)

        shadow_clean = cv2.morphologyEx(raw_shadow, cv2.MORPH_OPEN, kernel, iterations=1)
        shadow_mask = cv2.morphologyEx(shadow_clean, cv2.MORPH_CLOSE, kernel, iterations=1)
    # Combined obscured mask
    obscured_mask = cv2.bitwise_or(cloud_mask, shadow_mask)

    cloud_px = int(np.count_nonzero(cloud_mask > 0))
    shadow_px = int(np.count_nonzero(shadow_mask > 0))
    obscured_px = int(np.count_nonzero(obscured_mask > 0))

    return {
        "cloud_mask": cloud_mask,
        "shadow_mask": shadow_mask,
        "obscured_mask": obscured_mask,
        "total_pixels": total_pixels,
        "cloud_pixels": cloud_px,
        "shadow_pixels": shadow_px,
        "obscured_pixels": obscured_px,
        "cloud_percentage": round((cloud_px / max(1, total_pixels)) * 100.0, 2),
        "shadow_percentage": round((shadow_px / max(1, total_pixels)) * 100.0, 2),
        "obscured_percentage": round((obscured_px / max(1, total_pixels)) * 100.0, 2),
    }


def remove_clouds_with_reference(
    cloudy_image: np.ndarray,
    clear_reference: np.ndarray,
    cloud_mask: np.ndarray,
    shadow_mask: Optional[np.ndarray] = None,
    enable_alignment: bool = True,
    blend_boundary: bool = True,
) -> Dict[str, Any]:
    """
    Replaces cloud-obscured and shadowed pixels in a target image using a valid,
    aligned temporal clear observation of the same geographical area.

    Crucial Technical Rule:
    Does NOT fabricate terrain; strictly pulls observed pixels from the aligned clear reference.
    Feathered alpha boundary blending is applied exclusively at the transition perimeter to avoid
    hard step seams without modifying internal reference pixels.

    Args:
        cloudy_image: Input RGB image with clouds.
        clear_reference: Clear RGB image of the same area.
        cloud_mask: Binary mask of clouds (255 for cloud).
        shadow_mask: Optional binary mask of shadows.
        enable_alignment: Whether to run ORB feature alignment.
        blend_boundary: Whether to feather seams at the mask boundary.

    Returns:
        dict containing de-clouded output, alignment metadata, and replacement statistics.
    """
    if cloudy_image.ndim == 2:
        cloudy_image = cv2.cvtColor(cloudy_image, cv2.COLOR_GRAY2RGB)
    elif cloudy_image.shape[2] == 4:
        cloudy_image = cv2.cvtColor(cloudy_image, cv2.COLOR_RGBA2RGB)

    if clear_reference.ndim == 2:
        clear_reference = cv2.cvtColor(clear_reference, cv2.COLOR_GRAY2RGB)
    elif clear_reference.shape[2] == 4:
        clear_reference = cv2.cvtColor(clear_reference, cv2.COLOR_RGBA2RGB)

    h, w = cloudy_image.shape[:2]
    # Standardize reference dimensions to match cloudy image
    ref_resized = cv2.resize(clear_reference, (w, h), interpolation=cv2.INTER_LINEAR)

    align_meta = {"enabled": enable_alignment, "success": False, "message": "Alignment disabled"}
    if enable_alignment:
        aligned_ref, align_meta = align_images_feature_based(cloudy_image, ref_resized)
        align_meta["enabled"] = True
    else:
        aligned_ref = ref_resized

    if cloud_mask.ndim == 3:
        cloud_mask = cv2.cvtColor(cloud_mask, cv2.COLOR_RGB2GRAY)
    if cloud_mask.shape != (h, w):
        cloud_mask = cv2.resize(cloud_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Combine cloud and shadow masks
    if shadow_mask is not None:
        if shadow_mask.ndim == 3:
            shadow_mask = cv2.cvtColor(shadow_mask, cv2.COLOR_RGB2GRAY)
        if shadow_mask.shape != (h, w):
            shadow_mask = cv2.resize(shadow_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        total_obscured = cv2.bitwise_or(cloud_mask, shadow_mask)
    else:
        total_obscured = cloud_mask.copy()

    total_obscured_px = int(np.count_nonzero(total_obscured > 0))

    # A warped reference leaves a black border where it has no pixels; nothing is taken from there
    if align_meta.get("homography") is not None:
        coverage = cv2.warpPerspective(
            np.full(ref_resized.shape[:2], 255, dtype=np.uint8),
            np.array(align_meta["homography"], dtype=np.float64),
            (w, h),
            flags=cv2.INTER_NEAREST,
        )
        total_obscured = cv2.bitwise_and(total_obscured, coverage)

    # Initialize de-clouded output
    declouled_image = cloudy_image.copy()

    if total_obscured_px == 0:
        return {
            "declouled_image": declouled_image,
            "declouded_image": declouled_image,
            "aligned_reference": aligned_ref,
            "alignment_metadata": align_meta,
            "total_pixels": h * w,
            "obscured_pixels": 0,
            "replaced_pixels": 0,
            "replacement_percentage": 0.0,
            "method": "No clouds detected to replace",
        }

    if blend_boundary:
        # Smooth alpha feathering on the boundary (kernel 7x7)
        mask_blur = cv2.GaussianBlur(total_obscured.astype(np.float32) / 255.0, (7, 7), 0)
        if align_meta.get("homography") is not None:
            mask_blur[coverage == 0] = 0.0
        mask_blur_3d = np.repeat(mask_blur[:, :, np.newaxis], 3, axis=2)

        # Blend: (1 - mask)*cloudy + mask*reference
        declouled_float = (1.0 - mask_blur_3d) * cloudy_image.astype(np.float32) + mask_blur_3d * aligned_ref.astype(np.float32)
        declouled_image = np.clip(declouled_float, 0, 255).astype(np.uint8)
    else:
        # Direct pixel replacement
        declouled_image[total_obscured > 0] = aligned_ref[total_obscured > 0]

    replaced_px = int(np.count_nonzero(total_obscured > 0))
    rep_pct = (replaced_px / max(1, total_obscured_px)) * 100.0

    return {
        "declouled_image": declouled_image,
        "declouded_image": declouled_image,
        "aligned_reference": aligned_ref,
        "alignment_metadata": align_meta,
        "total_pixels": h * w,
        "obscured_pixels": total_obscured_px,
        "replaced_pixels": replaced_px,
        "replacement_percentage": round(rep_pct, 2),
        "method": "Temporal Clear Reference Observation Replacement",
    }


def inpaint_cloudy_regions(
    cloudy_image: np.ndarray,
    obscured_mask: np.ndarray,
    inpaint_radius: int = 5,
    method: int = cv2.INPAINT_TELEA,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Computes an illustrative mathematical fill using Navier-Stokes or Telea biharmonic interpolation.

    CRITICAL SCIENTIFIC WARNING:
    Inpainting merely propagates boundary color gradients into the hole. It CANNOT recover
    hidden ground terrain, road networks, or water bodies. It is provided strictly for
    aesthetic visualization and must NEVER be used for scientific disaster estimation.
    """
    # Ensure mask is uint8 single channel
    mask = obscured_mask.astype(np.uint8)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)

    # Convert RGB to BGR for cv2.inpaint
    bgr = cv2.cvtColor(cloudy_image, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, mask, inpaintRadius=inpaint_radius, flags=method)
    inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

    meta = {
        "is_real_recovery": False,
        "method_name": "Telea Fast Marching Inpainting (Interpolation)",
        "disclaimer": "ESTIMATED VISUAL FILL: Synthesized from surrounding edge pixels. Does NOT reflect actual terrain hidden beneath clouds.",
        "pixels_interpolated": int(np.count_nonzero(mask > 0)),
    }

    return inpainted_rgb, meta


def full_pipeline(
    img_before: np.ndarray,
    img_after: np.ndarray,
    threshold_value: int = 40,
    use_otsu: bool = False,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    open_iter: int = 1,
    close_iter: int = 1,
    min_contour_area: int = 100,
    enable_alignment: bool = False,
    reference_mask: Optional[np.ndarray] = None,
    cloud_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Executes the complete end-to-end image processing pipeline and bundles all
    intermediate and final visualizations with metrics.
    When cloud_mask is supplied, cloud-obscured pixels are excluded from valid comparison statistics!
    """
    # 1. Prepare and standardize dimensions
    b_prep, a_prep, prep_meta = prepare_images(img_before, img_after)

    # 2. Alignment (Optional)
    align_meta = {"enabled": enable_alignment, "success": False, "message": "Alignment disabled"}
    if enable_alignment:
        a_prep, align_meta = align_images_feature_based(b_prep, a_prep)
        align_meta["enabled"] = True

    # 3. Grayscale conversion
    b_gray = compute_grayscale(b_prep)
    a_gray = compute_grayscale(a_prep)

    # 4. Absolute Differencing
    diff_img = compute_difference(b_gray, a_gray)

    # 5. Binary Thresholding
    raw_mask, effective_thresh = apply_threshold(
        diff_img, threshold_value=threshold_value, use_otsu=use_otsu
    )

    # 6. Morphological Noise Reduction
    morph_mask = apply_morphology(
        raw_mask,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        open_iterations=open_iter,
        close_iterations=close_iter,
    )

    # 7. Standardize cloud mask if provided. A cloud in one image differs from the ground
    # in the other, so obscured pixels are dropped before regions are counted.
    cloud_mask_resized = None
    region_input = morph_mask
    if cloud_mask is not None:
        h, w = b_prep.shape[:2]
        cloud_mask_resized = cv2.resize(cloud_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if cloud_mask_resized.ndim == 3:
            cloud_mask_resized = cv2.cvtColor(cloud_mask_resized, cv2.COLOR_RGB2GRAY)
        region_input = cv2.bitwise_and(morph_mask, cv2.bitwise_not(cloud_mask_resized))

    # 8. Contour Filtering
    final_mask, contours, region_meta = filter_contours(
        region_input, min_area=min_contour_area
    )

    # 9. Visualizations
    heatmap_rgb = generate_color_map(diff_img)
    overlay_rgb = generate_overlay(
        a_prep, final_mask, contours=contours, alpha=0.45, draw_boxes=True, draw_outlines=True,
        cloud_mask=cloud_mask_resized,
    )

    # 10. Pixel Statistics (with cloud exclusion if mask present)
    stats = calculate_change_statistics(final_mask, region_meta, cloud_mask=cloud_mask_resized)

    # 11. Optional Evaluation against ground truth
    eval_metrics = None
    if reference_mask is not None:
        eval_metrics = evaluate_against_reference(final_mask, reference_mask)

    return {
        "before_processed": b_prep,
        "after_processed": a_prep,
        "before_gray": b_gray,
        "after_gray": a_gray,
        "diff_gray": diff_img,
        "raw_mask": raw_mask,
        "morph_mask": morph_mask,
        "final_mask": final_mask,
        "cloud_mask": cloud_mask_resized,
        "heatmap": heatmap_rgb,
        "overlay": overlay_rgb,
        "contours": contours,
        "regions": region_meta,
        "statistics": stats,
        "preparation_metadata": prep_meta,
        "alignment_metadata": align_meta,
        "effective_threshold": effective_thresh,
        "evaluation_metrics": eval_metrics,
        "parameters": {
            "threshold_value": threshold_value,
            "use_otsu": use_otsu,
            "effective_threshold": effective_thresh,
            "kernel_size": kernel_size,
            "kernel_shape": kernel_shape,
            "open_iterations": open_iter,
            "close_iterations": close_iter,
            "min_contour_area": min_contour_area,
            "alignment_enabled": enable_alignment,
            "cloud_mask_applied": cloud_mask_resized is not None,
        },
    }
