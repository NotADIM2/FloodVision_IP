"""
FloodVision: Report Generation Module
======================================
Generates downloadable, multi-page professional PDF reports using ReportLab for:
1. Flood Damage Analysis (including cloud-masked comparison statistics).
2. Cloud Detection & Restoration (with temporal reference metrics and caveats).
"""

import io
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import numpy as np

from reportlab import rl_config
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    HRFlowable,
    KeepTogether,
)


REPORT_IMAGE_MAX_PX = 1000
# Store images as binary. Text encoding them adds 25% to the file and is slow in pure Python.
rl_config.useA85 = 0


def _save_temp_image(img_rgb: np.ndarray, prefix: str = "fig") -> str:
    """Helper to save a numpy image to a temporary PNG file for ReportLab, at print size."""
    fd, path = tempfile.mkstemp(suffix=".png", prefix=prefix + "_")
    os.close(fd)
    longest = max(img_rgb.shape[:2])
    if longest > REPORT_IMAGE_MAX_PX:
        ratio = REPORT_IMAGE_MAX_PX / longest
        size = (max(1, round(img_rgb.shape[1] * ratio)), max(1, round(img_rgb.shape[0] * ratio)))
        img_rgb = cv2.resize(img_rgb, size, interpolation=cv2.INTER_AREA)
    if img_rgb.ndim == 2:
        cv2.imwrite(path, img_rgb)
    else:
        cv2.imwrite(path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return path


def generate_pdf_report(
    pipeline_results: Dict[str, Any],
    output_path: Optional[str] = None,
    filename_before: str = "before_flood.jpg",
    filename_after: str = "after_flood.jpg",
    imagery_type: str = "Optical Satellite",
) -> bytes:
    """
    Constructs a comprehensive technical PDF report from flood pipeline execution output.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f2b48"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334e68"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#102a43"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#243b53"),
    )
    warning_style = ParagraphStyle(
        "WarningBox",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#610404"),
    )
    caption_style = ParagraphStyle(
        "FigCaption",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        alignment=1,
        textColor=colors.HexColor("#486581"),
    )

    story = []
    temp_files = []

    try:
        # Header Banner
        header_text = "<b>FloodVision</b> &mdash; Flood-Affected Region Analysis Technical Report"
        story.append(Paragraph(header_text, title_style))
        gen_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sub_text = (
            f"Disaster Management & Satellite Image Processing &bull; "
            f"Generated on {gen_time} &bull; Modality: {imagery_type}"
        )
        story.append(Paragraph(sub_text, subtitle_style))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0070f3"), spaceAfter=6))

        # 1. Execution Parameters
        story.append(Paragraph("1. Analysis Execution & Configuration", h2_style))

        params = pipeline_results.get("parameters", {})
        stats = pipeline_results.get("statistics", {})
        prep_meta = pipeline_results.get("preparation_metadata", {})
        align_meta = pipeline_results.get("alignment_metadata", {})

        proc_size = prep_meta.get("processed_size", (0, 0))
        orig_b = prep_meta.get("original_before_size", (0, 0))
        orig_a = prep_meta.get("original_after_size", (0, 0))

        config_data = [
            [
                Paragraph("<b>Baseline Image (Before):</b>", body_style),
                Paragraph(f"{filename_before} ({orig_b[0]}x{orig_b[1]})", body_style),
                Paragraph("<b>Analysis Threshold (θ):</b>", body_style),
                Paragraph(f"{params.get('effective_threshold')} / 255 {'(Otsu auto)' if params.get('use_otsu') else '(Manual)'}", body_style),
            ],
            [
                Paragraph("<b>Disaster Image (After):</b>", body_style),
                Paragraph(f"{filename_after} ({orig_a[0]}x{orig_a[1]})", body_style),
                Paragraph("<b>Morphology Kernel:</b>", body_style),
                Paragraph(f"{params.get('kernel_size')}x{params.get('kernel_size')} ({params.get('kernel_shape')})", body_style),
            ],
            [
                Paragraph("<b>Normalized Processing Grid:</b>", body_style),
                Paragraph(f"{proc_size[0]} x {proc_size[1]} pixels", body_style),
                Paragraph("<b>Min Contour Filter:</b>", body_style),
                Paragraph(f"{params.get('min_contour_area')} px²", body_style),
            ],
            [
                Paragraph("<b>Feature Alignment:</b>", body_style),
                Paragraph(f"{'Enabled (' + str(align_meta.get('inliers', 0)) + ' inliers)' if align_meta.get('enabled') and align_meta.get('success') else ('Disabled' if not align_meta.get('enabled') else 'Failed (Fallback)')}", body_style),
                Paragraph("<b>Cloud Masking Applied:</b>", body_style),
                Paragraph(f"{'Yes (Obscured pixels excluded)' if stats.get('cloud_mask_applied') else 'No'}", body_style),
            ],
        ]

        config_table = Table(config_data, colWidths=[120, 150, 120, 150])
        config_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0f4f8")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9e2ec")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(config_table)
        story.append(Spacer(1, 6))

        # 2. Quantitative Findings
        story.append(Paragraph("2. Quantitative Statistical Findings", h2_style))

        chg_pct = stats.get("changed_percentage", 0.0)
        chg_px = stats.get("changed_pixels", 0)
        num_reg = stats.get("number_of_regions", 0)
        largest_reg = stats.get("largest_region_pixels", 0)
        avg_reg = stats.get("average_region_pixels", 0.0)
        valid_px = stats.get("valid_pixels", stats.get("total_pixels", 0))

        stats_data = [
            ["Metric Name", "Observed Value", "Interpretation & Significance"],
            [
                "Candidate Changed Pixels",
                f"{chg_px:,} px",
                "Pixels exhibiting spectral shift exceeding the threshold.",
            ],
            [
                "Candidate Change Percentage",
                f"{chg_pct:.2f}%",
                f"Proportion relative to valid comparison area ({valid_px:,} px).",
            ],
            [
                "Discrete Detected Regions",
                f"{num_reg} clusters",
                "Contiguous connected components satisfying minimum spatial area.",
            ],
            [
                "Peak Inundation Cluster",
                f"{largest_reg:,} px",
                "Peak contiguous candidate flood retention zone.",
            ],
            [
                "Mean Candidate Region Area",
                f"{avg_reg:.1f} px",
                "Average spatial extent of identified anomalous segments.",
            ],
        ]

        if stats.get("cloud_mask_applied"):
            stats_data.append([
                "Valid Comparison Area",
                f"{stats.get('valid_percentage', 100):.2f}%",
                f"{stats.get('valid_pixels', 0):,} px evaluated; {stats.get('cloud_percentage', 0):.2f}% cloud-obscured excluded.",
            ])

        eval_m = pipeline_results.get("evaluation_metrics")
        if eval_m:
            stats_data.append([
                "Ground Truth Precision / Recall",
                f"{eval_m.get('precision', 0):.2f} / {eval_m.get('recall', 0):.2f}",
                "Validation against provided reference mask.",
            ])
            stats_data.append([
                "Intersection over Union (IoU) / F1",
                f"{eval_m.get('iou_jaccard', 0):.2f} / {eval_m.get('f1_dice', 0):.2f}",
                "Jaccard index and Dice coefficient of spatial overlap.",
            ])

        stats_table = Table(stats_data, colWidths=[150, 110, 280])
        stats_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102a43")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#e6f6ff")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bcccdc")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(stats_table)
        story.append(Spacer(1, 6))

        # 3. Embedded Visual Figures
        story.append(Paragraph("3. Visual Evidence & Spatial Processing Outputs", h2_style))

        b_img_path = _save_temp_image(pipeline_results["before_processed"], "b_prep")
        a_img_path = _save_temp_image(pipeline_results["after_processed"], "a_prep")
        diff_img_path = _save_temp_image(pipeline_results["diff_gray"], "diff")
        mask_img_path = _save_temp_image(pipeline_results["final_mask"], "mask")
        heat_img_path = _save_temp_image(pipeline_results["heatmap"], "heat")
        overlay_img_path = _save_temp_image(pipeline_results["overlay"], "overlay")
        temp_files.extend([b_img_path, a_img_path, diff_img_path, mask_img_path, heat_img_path, overlay_img_path])

        fig_w, fig_h = 165, 120

        img_row1 = [
            [
                RLImage(b_img_path, width=fig_w, height=fig_h),
                RLImage(a_img_path, width=fig_w, height=fig_h),
                RLImage(overlay_img_path, width=fig_w, height=fig_h),
            ],
            [
                Paragraph("<b>Figure 1: Baseline Image (Before)</b>", caption_style),
                Paragraph("<b>Figure 2: Disaster Image (After)</b>", caption_style),
                Paragraph("<b>Figure 3: Highlighted Overlay Output</b>", caption_style),
            ],
        ]
        table_row1 = Table(img_row1, colWidths=[180, 180, 180])
        table_row1.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(table_row1)
        story.append(Spacer(1, 4))

        img_row2 = [
            [
                RLImage(diff_img_path, width=fig_w, height=fig_h),
                RLImage(mask_img_path, width=fig_w, height=fig_h),
                RLImage(heat_img_path, width=fig_w, height=fig_h),
            ],
            [
                Paragraph("<b>Figure 4: AbsDiff Luminance</b>", caption_style),
                Paragraph("<b>Figure 5: Filtered Binary Mask</b>", caption_style),
                Paragraph("<b>Figure 6: Magnitude Heatmap (JET)</b>", caption_style),
            ],
        ]
        table_row2 = Table(img_row2, colWidths=[180, 180, 180])
        table_row2.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(table_row2)
        story.append(Spacer(1, 6))

        # 4. Methodological Summary
        story.append(Paragraph("4. Satellite Image Processing Methodology", h2_style))
        algo_text = (
            "<b>Grayscale Conversion:</b> Converts RGB into scalar perceived luminance via Y = 0.299R + 0.587G + 0.114B.<br/>"
            "<b>Absolute Differencing:</b> Computes D(x, y) = |I_before(x, y) - I_after(x, y)| avoiding underflow.<br/>"
            "<b>Binary Thresholding:</b> Partitions pixel domain using boundary T(x, y) = 255 if D(x, y) &gt; &theta; else 0.<br/>"
            "<b>Morphological Processing:</b> Elliptical opening suppresses speckle noise; closing bridges contiguous inundation.<br/>"
            "<b>Contour Spatial Filtering:</b> External border extraction with Green's theorem discards micro-clusters &lt; area_min.<br/>"
            "<b>Cloud Mask Integration:</b> Cloud-obscured regions are masked out so hidden terrain is not counted as unchanged."
        )
        story.append(Paragraph(algo_text, body_style))
        story.append(Spacer(1, 6))

        # 5. Scientific Limitations
        story.append(Paragraph("5. Scientific Limitations & Interpretation Notice", h2_style))
        limitation_text = (
            "<b>CRITICAL NOTICE:</b> This system utilizes <i>traditional computer vision change detection</i>, "
            "NOT a trained AI flood detector. Detected regions indicate <b>candidate visual changes</b>, "
            "which may stem from temporary cloud cover, cloud shadows, seasonal vegetation shifts, sun glint, "
            "or sensor calibration differences. Calculating physical area (km²) or water volume requires calibrated "
            "geospatial georeferencing (GeoTIFF) and digital elevation models (DEM)."
        )
        warn_table = Table([[Paragraph(limitation_text, warning_style)]], colWidths=[540])
        warn_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff5f5")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#feb2b2")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ])
        )
        story.append(warn_table)

        doc.build(story)
        pdf_bytes = buffer.getvalue()

        if output_path:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "wb") as f:
                f.write(pdf_bytes)

        return pdf_bytes

    finally:
        for p in temp_files:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass


def generate_cloud_removal_pdf_report(
    cloud_results: Dict[str, Any],
    cloudy_image: np.ndarray,
    declouled_image: Optional[np.ndarray] = None,
    cloud_mask: Optional[np.ndarray] = None,
    shadow_mask: Optional[np.ndarray] = None,
    aligned_reference: Optional[np.ndarray] = None,
    output_path: Optional[str] = None,
    filename_cloudy: str = "cloudy_observation.png",
    filename_reference: Optional[str] = "clear_reference.png",
    imagery_type: str = "Optical Satellite",
    declouded_image: Optional[np.ndarray] = None,
) -> bytes:
    """
    Constructs a professional technical PDF report for Cloud Detection & Removal workflow.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f2b48"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334e68"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#102a43"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#243b53"),
    )
    warning_style = ParagraphStyle(
        "WarningBox",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#610404"),
    )
    caption_style = ParagraphStyle(
        "FigCaption",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        alignment=1,
        textColor=colors.HexColor("#486581"),
    )

    story = []
    temp_files = []

    try:
        # Header Banner
        header_text = "<b>FloodVision</b> &mdash; Cloud Detection & Restoration Technical Report"
        story.append(Paragraph(header_text, title_style))
        gen_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sub_text = (
            f"Disaster Management & Satellite Image Processing &bull; "
            f"Generated on {gen_time} &bull; Modality: {imagery_type}"
        )
        story.append(Paragraph(sub_text, subtitle_style))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0070f3"), spaceAfter=6))

        # 1. Execution Parameters
        story.append(Paragraph("1. Cloud Processing Configuration", h2_style))

        h, w = cloudy_image.shape[:2]
        has_ref = aligned_reference is not None
        restored_img = declouded_image if declouded_image is not None else declouled_image
        if restored_img is None:
            restored_img = cloudy_image

        ref_display = filename_reference if (has_ref and filename_reference) else ("Clear Reference" if has_ref else "None (Masking Only)")

        method_label = "Temporal Reference Replacement" if has_ref else cloud_results.get("method", "Intelligent Single-Image Inpainting")
        align_meta = cloud_results.get("alignment_metadata") or {}
        if not has_ref:
            alignment_label = "N/A (Single-Image Mode)"
        elif align_meta.get("success"):
            alignment_label = f"ORB Homography Aligned ({align_meta.get('inliers', 0)} inliers)"
        else:
            alignment_label = "Not aligned (reference used as supplied)"
        config_data = [
            [
                Paragraph("<b>Target Capture:</b>", body_style),
                Paragraph(f"{filename_cloudy} ({w}x{h} px)", body_style),
                Paragraph("<b>Clear Reference Image:</b>", body_style),
                Paragraph(f"{ref_display}", body_style),
            ],
            [
                Paragraph("<b>Restoration Method:</b>", body_style),
                Paragraph(f"{method_label}", body_style),
                Paragraph("<b>Geometric Alignment:</b>", body_style),
                Paragraph(alignment_label, body_style),
            ],
        ]

        config_table = Table(config_data, colWidths=[130, 140, 130, 140])
        config_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0f4f8")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9e2ec")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(config_table)
        story.append(Spacer(1, 6))

        # 2. Cloud Statistics Table
        story.append(Paragraph("2. Quantitative Cloud & Obscuration Metrics", h2_style))

        total_px = cloud_results.get("total_pixels", h * w)
        cloud_px = cloud_results.get("cloud_pixels", int(np.count_nonzero(cloud_mask > 0)))
        cloud_pct = cloud_results.get("cloud_percentage", (cloud_px / max(1, total_px)) * 100)
        shadow_px = cloud_results.get("shadow_pixels", int(np.count_nonzero(shadow_mask > 0)) if shadow_mask is not None else 0)
        shadow_pct = cloud_results.get("shadow_percentage", (shadow_px / max(1, total_px)) * 100)
        replaced_px = cloud_results.get("replaced_pixels", cloud_px if has_ref else 0)
        rep_pct = cloud_results.get("replacement_percentage", 100.0 if has_ref else 0.0)

        stats_data = [
            ["Metric Name", "Observed Value", "Interpretation & Significance"],
            [
                "Cloud-Obscured Pixels",
                f"{cloud_px:,} px ({cloud_pct:.2f}%)",
                "High-reflectance, low-saturation optical cloud cover.",
            ],
            [
                "Cloud Shadow Pixels",
                f"{shadow_px:,} px ({shadow_pct:.2f}%)",
                "Low-reflectance terrain shaded by cloud formations.",
            ],
            [
                "Total Obscured Surface",
                f"{(cloud_px + shadow_px):,} px ({((cloud_px + shadow_px)/max(1, total_px)*100):.2f}%)",
                "Total area where optical surface reflectance is degraded.",
            ],
            [
                "Pixels Restored",
                f"{replaced_px:,} px ({rep_pct:.2f}%)",
                f"{'Replaced using verified clear reference.' if has_ref else ('Restored via edge-guided inpainting.' if replaced_px > 0 else 'Clean optical observation.')}",
            ],
        ]

        stats_table = Table(stats_data, colWidths=[150, 110, 280])
        stats_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102a43")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#e6f6ff")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bcccdc")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(stats_table)
        story.append(Spacer(1, 6))

        # 3. Visual Figures
        story.append(Paragraph("3. Visual Evidence & Restoration Output", h2_style))

        cloudy_path = _save_temp_image(cloudy_image, "cloudy")
        mask_path = _save_temp_image(cloud_mask if cloud_mask is not None else np.zeros((h, w), dtype=np.uint8), "cloud_mask")
        decloud_path = _save_temp_image(restored_img, "decloud")
        temp_files.extend([cloudy_path, mask_path, decloud_path])

        fig_w, fig_h = 165, 120

        fig_row = [
            [
                RLImage(cloudy_path, width=fig_w, height=fig_h),
                RLImage(mask_path, width=fig_w, height=fig_h),
                RLImage(decloud_path, width=fig_w, height=fig_h),
            ],
            [
                Paragraph("<b>Figure 1: Original Cloudy Capture</b>", caption_style),
                Paragraph("<b>Figure 2: Detected Cloud Mask</b>", caption_style),
                Paragraph(f"<b>Figure 3: {'Restored via Reference' if has_ref else 'Processed Target'}</b>", caption_style),
            ],
        ]
        fig_table = Table(fig_row, colWidths=[180, 180, 180])
        fig_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(fig_table)
        story.append(Spacer(1, 6))

        # 4. Critical Technical Rule & Limitations
        story.append(Paragraph("4. Crucial Scientific & Technical Rules", h2_style))
        crit_text = (
            "<b>PHYSICAL LIMITATION:</b> An optical RGB camera receives zero photons from ground terrain covered by thick opaque clouds. "
            "Therefore, <i>no classical computer vision algorithm can mathematically reconstruct real ground features beneath clouds from a single image alone</i>.<br/>"
            "<b>RESPONSIBLE RESTORATION:</b> Real cloud removal requires a verified, clear-sky temporal observation of the same geographical area. "
            "Pixel replacement transfers genuine observed radiance from the clear reference into the cloud mask. "
            "Naive inpainting must never be presented as true satellite data, as it merely interpolates adjacent border colors."
        )
        warn_table = Table([[Paragraph(crit_text, warning_style)]], colWidths=[540])
        warn_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff5f5")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#feb2b2")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ])
        )
        story.append(warn_table)

        doc.build(story)
        pdf_bytes = buffer.getvalue()

        if output_path:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "wb") as f:
                f.write(pdf_bytes)

        return pdf_bytes

    finally:
        for p in temp_files:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass


def generate_flood_risk_pdf_report(
    risk_results: Dict[str, Any],
    filename_input: str = "satellite_capture.png",
    output_path: Optional[str] = None,
    location_name: Optional[str] = None,
    acquisition_date: Optional[str] = None,
    imagery_type: str = "Optical Satellite",
) -> bytes:
    """
    Constructs a professional technical PDF report for Single-Image Flood Risk & Susceptibility Assessment.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f2b48"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334e68"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0f2b48"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#102a43"),
    )
    caption_style = ParagraphStyle(
        "CaptionStyle",
        parent=styles["Italic"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#627d98"),
        alignment=1,
    )
    alert_style = ParagraphStyle(
        "AlertBox",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#822727"),
    )

    story = []
    temp_files = []

    try:
        # Title Header
        story.append(Paragraph("FLOODVISION // DISASTER RISK ASSESSMENT", subtitle_style))
        story.append(Paragraph("Satellite Flood Susceptibility Technical Audit Report", title_style))
        report_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        story.append(Paragraph(f"<b>Generated:</b> {report_timestamp} | <b>Workflow:</b> Single-Image Optical Hydrological Assessment", subtitle_style))
        story.append(Spacer(1, 10))

        # Metadata Table
        stats = risk_results.get("statistics", {})
        geo_ctx = risk_results.get("geospatial_context", {})
        loc_str = location_name or geo_ctx.get("location_name") or "Unspecified Location"
        if geo_ctx.get("latitude") is not None and geo_ctx.get("longitude") is not None:
            loc_str += f" ({geo_ctx['latitude']:.4f}° N, {geo_ctx['longitude']:.4f}° E)"
        date_str = acquisition_date or geo_ctx.get("acquisition_date") or "Unspecified Date"

        meta_data = [
            [
                Paragraph(f"<b>Analyzed Image:</b> {filename_input}", body_style),
                Paragraph(f"<b>Sensor Class:</b> {imagery_type}", body_style),
            ],
            [
                Paragraph(f"<b>Geographical Location:</b> {loc_str}", body_style),
                Paragraph(f"<b>Capture Date:</b> {date_str}", body_style),
            ],
            [
                Paragraph(f"<b>Analyzed Terrain Area:</b> {stats.get('total_pixels', 0):,} pixels", body_style),
                Paragraph(f"<b>Digital Elevation (SRTM):</b> {geo_ctx.get('elevation_status', 'N/A')}", body_style),
            ],
            [
                Paragraph(f"<b>Precipitation Context:</b> {geo_ctx.get('rain_status', 'N/A')}", body_style),
                Paragraph(f"<b>Methodology:</b> RFSI Hydrological Proximity & Surface Index", body_style),
            ],
        ]
        meta_table = Table(meta_data, colWidths=[270, 270])
        meta_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0f4f8")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#bcccdc")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9e2ec")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(meta_table)
        story.append(Spacer(1, 10))

        # Risk Classification Statistics Table
        story.append(Paragraph("1. Relative Flood Susceptibility Breakdown", h2_style))
        stats_table_data = [
            ["Susceptibility Category", "Pixel Count", "% of Land Area", "Hydrological Significance"],
            [
                "Higher Relative Susceptibility",
                f"{stats.get('high_risk_pixels', 0):,} px",
                f"{stats.get('high_risk_percentage', 0.0):.2f}%",
                "Immediate riparian buffer & low-albedo drainage corridors",
            ],
            [
                "Moderate Relative Susceptibility",
                f"{stats.get('moderate_risk_pixels', 0):,} px",
                f"{stats.get('moderate_risk_percentage', 0.0):.2f}%",
                "Transition zone subject to surface runoff pooling",
            ],
            [
                "Lower Relative Susceptibility",
                f"{stats.get('low_risk_pixels', 0):,} px",
                f"{stats.get('low_risk_percentage', 0.0):.2f}%",
                "Elevated topography or dense vegetative ground cover",
            ],
            [
                "Identified Water Bodies",
                f"{stats.get('water_pixels', 0):,} px",
                f"{stats.get('water_percentage', 0.0):.2f}% (total)",
                "Permanent rivers, reservoirs, and natural streams",
            ],
            [
                "Unknown / Insufficient Data",
                f"{stats.get('unknown_pixels', 0):,} px",
                f"{stats.get('unknown_percentage', 0.0):.2f}%",
                "Unclassified pixels with missing or insufficient telemetry",
            ],
        ]
        stats_table = Table(stats_table_data, colWidths=[140, 80, 90, 230])
        stats_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2b48")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("ALIGN", (1, 0), (2, -1), "CENTER"),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#fff5f5")),
                ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#fffaf0")),
                ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#f0fdf4")),
                ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#f0f9ff")),
                ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#f8fafc")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bcccdc")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(stats_table)
        story.append(Spacer(1, 12))

        # Side-by-Side Visual Comparison
        story.append(Paragraph("2. Earth Observation & Analytical Risk Overlay", h2_style))
        orig_img = risk_results.get("original_image")
        overlay_img = risk_results.get("risk_overlay")

        orig_path = _save_temp_image(orig_img, prefix="orig_sat")
        overlay_path = _save_temp_image(overlay_img, prefix="overlay_sat")
        temp_files.extend([orig_path, overlay_path])

        fig_width = 255
        fig_height = 200
        vis_row = [
            [
                RLImage(orig_path, width=fig_width, height=fig_height),
                RLImage(overlay_path, width=fig_width, height=fig_height),
            ],
            [
                Paragraph("<b>Figure 1a:</b> Original Earth Observation", caption_style),
                Paragraph("<b>Figure 1b:</b> Computed Flood Susceptibility Overlay", caption_style),
            ],
        ]
        vis_table = Table(vis_row, colWidths=[270, 270])
        vis_table.setStyle(
            TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(KeepTogether([vis_table]))
        story.append(Spacer(1, 10))

        # Evidence Summary Bullets
        story.append(Paragraph("3. Analytical Evidence & Environmental Context", h2_style))
        evidence_list = risk_results.get("evidence_summary", [])
        for ev in evidence_list:
            story.append(Paragraph(f"• {ev}", body_style))
        story.append(Spacer(1, 8))

        # Scientific Disclaimer Box
        alert_p = Paragraph(
            "<b>SCIENTIFIC METHODOLOGY & LIMITATIONS:</b><br/>"
            "This document presents a deterministic relative flood-susceptibility assessment computed via "
            "optical Euclidean proximity decay, visible surface reflectance infiltration proxies (GLI/VARI), and digital elevation context. "
            "It establishes empirical relative vulnerability and does NOT establish calibrated hydrodynamic flood routing boundaries "
            "or guarantee absolute safety for any zone.",
            alert_style,
        )
        alert_table = Table([[alert_p]], colWidths=[540])
        alert_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff5f5")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#e53e3e")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ])
        )
        story.append(KeepTogether([alert_table]))

        doc.build(story)
        pdf_bytes = buffer.getvalue()

        if output_path:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "wb") as f:
                f.write(pdf_bytes)

        return pdf_bytes

    finally:
        for p in temp_files:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

