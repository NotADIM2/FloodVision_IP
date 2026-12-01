"""
FloodVision: Satellite Flood Risk & Cloud Removal
==================================================
A Streamlit interface for classical, explainable satellite image analysis:
1. Single-image relative flood susceptibility assessment.
2. Physics-based optical cloud & shadow detection and temporal reference restoration.
3. Before/after change detection that excludes cloud-obscured pixels from statistics.
4. Interactive scene viewers, mask inspection, and PDF reports.
"""

import os
import time
import uuid
import numpy as np
from PIL import Image
import streamlit as st

# Local processing and reporting modules
from image_processing import (
    generate_overlay,
    full_pipeline,
    detect_clouds_and_shadows,
    remove_clouds_with_reference,
    inpaint_cloudy_regions,
)
from flood_risk import assess_flood_susceptibility, fetch_geospatial_context, DEFAULT_DECAY_SHARE
from report_generator import (
    generate_pdf_report,
    generate_cloud_removal_pdf_report,
    generate_flood_risk_pdf_report,
)
from utils import (
    validate_and_load_image,
    ImageValidationError,
    convert_array_to_bytes,
    load_sample_datasets,
    load_cloud_sample_datasets,
    load_real_satellite_samples,
)
from ui_components import (
    inject_theme,
    render_html,
    esc,
    page_header,
    panel,
    note,
    empty_state,
    stat_grid,
    kv_list,
    pill,
    risk_breakdown,
    thumbnail,
    mount_dashboard,
    mount_risk_viewer,
    mount_compare_viewer,
)

# Page configuration
st.set_page_config(
    page_title="FloodVision",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_OPTIONS = ["Home", "Flood Analysis", "Cloud Removal", "Results & Export", "About"]
FLOOD_TABS = ["Flood risk", "Before / after"]
IMAGE_TYPES = ["png", "jpg", "jpeg", "jfif", "tif", "tiff", "webp", "bmp", "gif", "jp2", "heic", "heif", "pdf"]
LOCATION_OVERRIDES = ("p_risk_user_loc", "p_risk_user_date", "p_risk_user_lat", "p_risk_user_lon")
DISCLAIMER = "Relative susceptibility, not a forecast."
UPLOAD_MODE = "Upload my own"

inject_theme()


# ==============================================================================
# FORMATTING HELPERS
# ==============================================================================
def format_coords(lat, lon) -> str:
    if lat is None or lon is None:
        return "Not provided"
    return f"{abs(lat):.4f}° {'N' if lat >= 0 else 'S'}, {abs(lon):.4f}° {'E' if lon >= 0 else 'W'}"


def context_value(geo: dict, key: str, unit: str) -> str:
    """Report a looked-up context value, or say plainly why there is none."""
    if geo.get("latitude") is None or geo.get("longitude") is None:
        return "Needs coordinates"
    value = geo.get(key)
    return f"{value} {unit}" if value is not None else "Unavailable"


@st.cache_data(ttl=1800, max_entries=32, show_spinner=False)
def cached_geospatial_context(lat, lon) -> dict:
    """One network lookup per place, so moving a slider re-runs instantly."""
    return fetch_geospatial_context(lat, lon)


# ==============================================================================
# DATASET LOADERS
# ==============================================================================
def load_real_sample(item: dict):
    """Stage one of the bundled real satellite scenes for flood risk assessment."""
    img, meta = validate_and_load_image(item["image_path"])
    meta["geospatial"] = {
        "location_name": item.get("location_name"),
        "latitude": item.get("latitude"),
        "longitude": item.get("longitude"),
        "acquisition_date": item.get("acquisition_date"),
        "sensor": item.get("imagery_type"),
        "source": item.get("source"),
        "data_attribution": item.get("attribution"),
        "has_gps": True,
        "has_geo": True,
    }
    st.session_state["risk_image"] = img
    st.session_state["risk_meta"] = meta
    st.session_state["risk_dataset_info"] = item
    st.session_state["risk_results"] = None
    st.session_state["risk_pdf_bytes"] = None
    st.session_state["risk_source"] = "sample"
    st.session_state["risk_upload_error"] = None


def load_flood_pair(item: dict):
    """Stage a bundled before/after pair for change detection."""
    b, bm = validate_and_load_image(item["before_path"])
    a, am = validate_and_load_image(item["after_path"])
    st.session_state["flood_before"] = b
    st.session_state["flood_before_meta"] = bm
    st.session_state["flood_after"] = a
    st.session_state["flood_after_meta"] = am
    st.session_state["flood_dataset_info"] = item
    st.session_state["flood_results"] = None
    st.session_state["flood_upload_error"] = None
    st.session_state["flood_pdf_bytes"] = None
    if item.get("reference_mask_path") and os.path.exists(item["reference_mask_path"]):
        st.session_state["flood_gt"] = np.array(Image.open(item["reference_mask_path"]).convert("L"), dtype=np.uint8)
    else:
        st.session_state["flood_gt"] = None


def load_cloud_sample(cloudy_path: str, clear_path, title: str, imagery_type: str):
    """Stage a bundled cloudy image, with its clear reference when one exists."""
    ct, ctm = validate_and_load_image(cloudy_path)
    st.session_state["cloud_target"] = ct
    st.session_state["cloud_target_meta"] = ctm
    st.session_state["cloud_reference"] = None
    st.session_state["cloud_reference_meta"] = None
    if clear_path:
        rt, rtm = validate_and_load_image(clear_path)
        st.session_state["cloud_reference"] = rt
        st.session_state["cloud_reference_meta"] = rtm
    st.session_state["cloud_results"] = None
    st.session_state["cloud_pdf_bytes"] = None
    st.session_state["cloud_dataset_info"] = {"title": title, "imagery_type": imagery_type}
    st.session_state["cloud_source"] = "sample"
    st.session_state["cloud_upload_error"] = None


# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================
if "nav" not in st.session_state:
    st.session_state["nav"] = "Home"

# Deep links such as ?nav=About are applied once, then removed so that the
# parameter cannot override later navigation.
qp_nav = st.query_params.get("nav")
if qp_nav:
    if qp_nav in NAV_OPTIONS:
        st.session_state["nav"] = qp_nav
    del st.query_params["nav"]

if "flood_samples" not in st.session_state:
    st.session_state["flood_samples"] = load_sample_datasets("sample_data")

if "cloud_samples" not in st.session_state:
    st.session_state["cloud_samples"] = load_cloud_sample_datasets("sample_data")

# Storage for Single-Image Flood Risk Assessment (Primary Workflow)
if "real_satellite_samples" not in st.session_state:
    st.session_state["real_satellite_samples"] = load_real_satellite_samples()

if "risk_image" not in st.session_state:
    st.session_state["risk_image"] = None
    st.session_state["risk_meta"] = None
    st.session_state["risk_results"] = None
    st.session_state["risk_dataset_info"] = None
    st.session_state["risk_pdf_bytes"] = None

# Storage for Before/After Change Detection
if "flood_before" not in st.session_state:
    st.session_state["flood_before"] = None
    st.session_state["flood_before_meta"] = None
    st.session_state["flood_after"] = None
    st.session_state["flood_after_meta"] = None
    st.session_state["flood_gt"] = None
    st.session_state["flood_dataset_info"] = None
    st.session_state["flood_results"] = None

# Storage for Cloud Removal (Initialized empty; loaded on demand or via user upload)
if "cloud_target" not in st.session_state:
    st.session_state["cloud_target"] = None
    st.session_state["cloud_target_meta"] = None
    st.session_state["cloud_reference"] = None
    st.session_state["cloud_reference_meta"] = None
    st.session_state["cloud_dataset_info"] = None
    st.session_state["cloud_results"] = None

# Auto-load a real Earth observation scene for Flood Risk on first run
if "pipeline_auto_initialized" not in st.session_state and st.session_state["risk_image"] is None and st.session_state["real_satellite_samples"]:
    load_real_sample(st.session_state["real_satellite_samples"][0])

# Auto-load the default pair for change detection on first run
if "pipeline_auto_initialized" not in st.session_state and st.session_state["flood_before"] is None and st.session_state["flood_samples"]:
    load_flood_pair(st.session_state["flood_samples"][0])


# ==============================================================================
# PIPELINE EXECUTION HELPERS
# ==============================================================================
def navigate_to(page_name, flood_tab=None):
    st.session_state["nav"] = page_name
    if flood_tab:
        st.session_state["flood_tab_default"] = flood_tab


def param(name: str, default):
    """Last chosen control value. Widget state is dropped when a page is left, so it is kept here."""
    return st.session_state.setdefault(f"p_{name}", default)


def queue_work(name: str, fn, *args):
    """Have run_pending_work call fn(*args) on the next run. Functions go by name: each run redefines them."""
    st.session_state.setdefault("pending_work", {})[name] = (fn.__name__, args)


def live_control(widget, label: str, name: str, default, rerun_fn, **kwargs):
    """A control that keeps its value across pages and re-runs its analysis the moment it changes."""
    def on_change():
        st.session_state[f"p_{name}"] = st.session_state[f"w_{name}"]
        queue_work(rerun_fn.__name__, rerun_fn)
    return widget(label, value=param(name, default), key=f"w_{name}", on_change=on_change, **kwargs)


def execute_cloud_removal_pipeline():
    c_img = st.session_state.get("cloud_target")
    if c_img is None:
        return False

    started = time.perf_counter()
    brightness_thresh = param("cloud_bright", 185)
    sat_thresh = param("cloud_sat", 70)
    enable_shadows = param("cloud_shadows", True)
    feather_seams = param("cloud_feather", True)
    det_res = detect_clouds_and_shadows(
        c_img,
        brightness_threshold=brightness_thresh,
        max_saturation_threshold=sat_thresh,
        detect_shadows=enable_shadows,
    )
    ref_img = st.session_state.get("cloud_reference")
    if ref_img is not None:
        rem_res = remove_clouds_with_reference(
            c_img,
            ref_img,
            det_res["cloud_mask"],
            shadow_mask=det_res["shadow_mask"],
            enable_alignment=True,
            blend_boundary=feather_seams,
        )
    else:
        inpainted, inpaint_meta = inpaint_cloudy_regions(c_img, det_res["obscured_mask"])
        obs_px = det_res["obscured_pixels"]
        rem_res = {
            "declouled_image": inpainted,
            "declouded_image": inpainted,
            "aligned_reference": None,
            "alignment_metadata": {"enabled": False, "success": True, "message": "Single-image intelligent inpainting applied"},
            "total_pixels": det_res["total_pixels"],
            "obscured_pixels": obs_px,
            "replaced_pixels": obs_px,
            # Same meaning as with a reference: the share of the obscured area that was filled
            "replacement_percentage": 100.0 if obs_px > 0 else 0.0,
            "inpaint_metadata": inpaint_meta,
            "method": "Intelligent Single-Image Inpainting" if obs_px > 0 else "Clear Observation Verified (0.0% Cloud Cover)",
        }

    st.session_state["cloud_results"] = {
        "run_id": uuid.uuid4().hex,
        "seconds": time.perf_counter() - started,
        "detection": det_res,
        "restoration": rem_res,
        "parameters": {
            "brightness_threshold": brightness_thresh,
            "saturation_threshold": sat_thresh,
            "detect_shadows": enable_shadows,
            "feather_seams": feather_seams,
        }
    }
    st.session_state["cloud_pdf_bytes"] = None
    return True


def execute_flood_analysis_pipeline():
    b_img = st.session_state.get("flood_before")
    a_img = st.session_state.get("flood_after")
    if b_img is None or a_img is None:
        return False

    active_cloud_mask = None
    if param("change_mask_clouds", True):
        c_detect = detect_clouds_and_shadows(a_img, brightness_threshold=185, max_saturation_threshold=70)
        if c_detect["cloud_pixels"] > 0:
            active_cloud_mask = c_detect["obscured_mask"]

    res = full_pipeline(
        b_img,
        a_img,
        threshold_value=param("change_threshold", 38),
        use_otsu=param("change_otsu", False),
        kernel_size=param("change_kernel", 5),
        min_contour_area=param("change_min_area", 80),
        enable_alignment=param("change_align", False),
        reference_mask=st.session_state.get("flood_gt"),
        cloud_mask=active_cloud_mask,
    )
    res["overlay"] = generate_overlay(
        res["after_processed"],
        res["final_mask"],
        contours=res["contours"],
        color_rgb=(0, 242, 254),
        alpha=0.45,
        draw_boxes=True,
        draw_outlines=True,
        cloud_mask=res.get("cloud_mask"),
    )
    res["run_id"] = uuid.uuid4().hex
    st.session_state["flood_results"] = res
    st.session_state["flood_pdf_bytes"] = None
    return True


def parse_coordinate(state_key: str):
    """A typed coordinate as a float, or None when it is empty or not a number."""
    try:
        return float((st.session_state.get(state_key) or "").strip())
    except ValueError:
        return None


def execute_flood_risk_pipeline():
    r_img = st.session_state.get("risk_image")
    if r_img is None:
        return False
    meta = st.session_state.get("risk_meta") or {}
    geo = meta.get("geospatial") or {}
    typed_lat = parse_coordinate("p_risk_user_lat")
    typed_lon = parse_coordinate("p_risk_user_lon")
    eff_lat = typed_lat if typed_lat is not None else geo.get("latitude")
    eff_lon = typed_lon if typed_lon is not None else geo.get("longitude")
    context = cached_geospatial_context(eff_lat, eff_lon)
    started = time.perf_counter()
    res = assess_flood_susceptibility(
        r_img,
        latitude=eff_lat,
        longitude=eff_lon,
        proximity_decay_px=max(r_img.shape[:2]) * param("risk_decay", DEFAULT_DECAY_SHARE * 100) / 100,
        water_darkness_threshold=param("risk_water", 120),
        geospatial_context=context,
        nodata_mask=meta.get("nodata_mask"),
    )
    res["run_id"] = uuid.uuid4().hex
    res["seconds"] = time.perf_counter() - started
    res["location_name"] = st.session_state.get("p_risk_user_loc") or geo.get("location_name")
    res["acquisition_date"] = st.session_state.get("p_risk_user_date") or geo.get("acquisition_date")
    res["sensor"] = geo.get("sensor")
    res["data_attribution"] = geo.get("data_attribution")
    res["filename"] = meta.get("filename", "satellite_capture.png")
    st.session_state["risk_results"] = res
    st.session_state["risk_pdf_bytes"] = None
    return True


def run_all_pipelines():
    """Run every workflow, staging the bundled samples if nothing is loaded."""
    if st.session_state.get("risk_image") is None and st.session_state.get("real_satellite_samples"):
        load_real_sample(st.session_state["real_satellite_samples"][0])
    if st.session_state.get("cloud_target") is None and st.session_state.get("cloud_samples"):
        c_item = st.session_state["cloud_samples"][0]
        load_cloud_sample(c_item["cloudy_path"], c_item.get("clear_path"), c_item["title"], c_item["imagery_type"])
    if st.session_state.get("flood_before") is None and st.session_state.get("flood_after") is None and st.session_state.get("flood_samples"):
        load_flood_pair(st.session_state["flood_samples"][0])
    execute_flood_risk_pipeline()
    execute_cloud_removal_pipeline()
    execute_flood_analysis_pipeline()


def select_real_scene(scene_id: str, samples: list):
    """Load a bundled scene and clear any location typed for the previous one."""
    for override in LOCATION_OVERRIDES:
        st.session_state.pop(override, None)
    # Cloud removal was following the previous upload, so it goes back to its own sample
    if st.session_state.get("cloud_source") == "shared":
        clear_cloud_target()
    load_real_sample(next(s for s in samples if s["id"] == scene_id))
    execute_flood_risk_pipeline()


# ==============================================================================
# UPLOADS AND RE-RUNS
# Streamlit can abort a script or callback at any session_state access when the user
# clicks something, so slow work is queued and run at the top of the script. An entry
# leaves the queue only once finished: an interrupted run starts it again rather than
# leaving a workflow on old data.
# An uploader is replaced as soon as it delivers a file: picking a second file in a
# filled one sends an empty value first, which would look like removing the image.
# ==============================================================================
def run_pending_work(status):
    pending = st.session_state.get("pending_work")
    if not pending:
        return
    with status, st.spinner("Working…"):
        for name, (fn_name, args) in list(pending.items()):
            try:
                globals()[fn_name](*args)
            except Exception:
                pending.pop(name, None)
                raise
            pending.pop(name, None)
    status.empty()


def upload_input(label: str, slot: str, handler, *args, where: str = "", **kwargs):
    nonce_key = f"{slot}_nonce"
    file = st.file_uploader(
        label,
        type=IMAGE_TYPES,
        key=f"up_{slot}_{where}_{st.session_state.get(nonce_key, 0)}",
        **kwargs,
    )
    if file is not None:
        queue_work(slot, handler, file, *args)
        st.session_state[nonce_key] = st.session_state.get(nonce_key, 0) + 1
        st.rerun()


def read_upload(upload, error_key: str):
    """Decode an uploaded file, or record a message the page can show. Returns (image, meta) or None."""
    try:
        upload.seek(0)
        loaded = validate_and_load_image(upload, upload.name)
    except ImageValidationError as e:
        st.session_state[error_key] = str(e).replace("Corrupted or invalid image file: ", "")
        return None
    except Exception:
        st.session_state[error_key] = f"Could not read '{upload.name}'."
        return None
    st.session_state[error_key] = None
    return loaded


def clear_cloud_target():
    st.session_state["cloud_target"] = None
    st.session_state["cloud_target_meta"] = None
    st.session_state["cloud_reference"] = None
    st.session_state["cloud_reference_meta"] = None
    st.session_state["cloud_results"] = None
    st.session_state["cloud_pdf_bytes"] = None
    st.session_state["cloud_dataset_info"] = None
    st.session_state["cloud_source"] = None


def clear_flood_pair():
    st.session_state["flood_before"] = None
    st.session_state["flood_before_meta"] = None
    st.session_state["flood_after"] = None
    st.session_state["flood_after_meta"] = None
    st.session_state["flood_gt"] = None
    st.session_state["flood_results"] = None
    st.session_state["flood_pdf_bytes"] = None
    st.session_state["flood_dataset_info"] = None


def run_cloud_pipeline_safely():
    try:
        execute_cloud_removal_pipeline()
    except Exception:
        st.session_state["cloud_results"] = None
        st.session_state["cloud_upload_error"] = "Could not process that image."


def run_pair_pipeline_safely():
    try:
        execute_flood_analysis_pipeline()
    except Exception:
        st.session_state["flood_results"] = None
        st.session_state["flood_upload_error"] = "Could not compare those images."


def adopt_upload_across_workflows(img, meta):
    """An upload replaces the sample data, so no page keeps describing a sample next to it."""
    if st.session_state.get("cloud_source") != "upload":
        clear_cloud_target()
        st.session_state["cloud_target"] = img
        st.session_state["cloud_target_meta"] = meta
        st.session_state["cloud_dataset_info"] = {"title": meta["filename"], "imagery_type": "User Upload"}
        st.session_state["cloud_source"] = "shared"
        run_cloud_pipeline_safely()
    if st.session_state.get("flood_dataset_info") is not None:
        clear_flood_pair()
        st.session_state["p_diff_mode"] = UPLOAD_MODE


def apply_risk_upload(upload, go_home: bool = False):
    loaded = read_upload(upload, "risk_upload_error")
    if loaded is None:
        return
    img, meta = loaded
    for override in LOCATION_OVERRIDES:
        st.session_state.pop(override, None)
    st.session_state["risk_image"] = img
    st.session_state["risk_meta"] = meta
    st.session_state["risk_dataset_info"] = None
    st.session_state["risk_source"] = "upload"
    try:
        execute_flood_risk_pipeline()
    except Exception:
        st.session_state["risk_image"] = None
        st.session_state["risk_meta"] = None
        st.session_state["risk_results"] = None
        st.session_state["risk_source"] = None
        st.session_state["risk_upload_error"] = f"Could not analyse '{upload.name}'."
        return
    adopt_upload_across_workflows(img, meta)
    if go_home:
        st.session_state["nav"] = "Home"


def apply_cloud_upload(upload):
    loaded = read_upload(upload, "cloud_upload_error")
    if loaded is None:
        return
    clear_cloud_target()
    st.session_state["cloud_target"], st.session_state["cloud_target_meta"] = loaded
    st.session_state["cloud_dataset_info"] = {"title": loaded[1]["filename"], "imagery_type": "User Upload"}
    st.session_state["cloud_source"] = "upload"
    run_cloud_pipeline_safely()


def apply_cloud_reference_upload(upload):
    loaded = read_upload(upload, "cloud_upload_error")
    if loaded is None:
        return
    st.session_state["cloud_reference"], st.session_state["cloud_reference_meta"] = loaded
    run_cloud_pipeline_safely()


def remove_cloud_reference():
    st.session_state["cloud_reference"] = None
    st.session_state["cloud_reference_meta"] = None
    queue_work("cloud_rerun", run_cloud_pipeline_safely)


def apply_pair_upload(upload, side: str):
    loaded = read_upload(upload, "flood_upload_error")
    if loaded is None:
        return
    if st.session_state.get("flood_dataset_info") is not None:
        clear_flood_pair()
    st.session_state[f"flood_{side}"], st.session_state[f"flood_{side}_meta"] = loaded
    st.session_state["flood_results"] = None
    st.session_state["flood_pdf_bytes"] = None
    run_pair_pipeline_safely()


def using_line(meta):
    """Which file a workflow is using. Its uploader is always empty."""
    if not meta:
        return
    resized = f" · reduced from {meta['source_width']:,} × {meta['source_height']:,}" if meta.get("resized") else ""
    render_html(f'<div class="using"><b>{esc(meta["filename"])}</b>{resized}</div>')


def show_upload_error(key: str):
    if st.session_state.get(key):
        st.error(st.session_state[key])


# Populate initial results so the first screen shows a real analysis
if "pipeline_auto_initialized" not in st.session_state:
    st.session_state["pipeline_auto_initialized"] = True
    with st.spinner("Preparing the sample scene…"):
        if st.session_state.get("risk_results") is None and st.session_state.get("risk_image") is not None:
            execute_flood_risk_pipeline()

        if st.session_state.get("flood_results") is None and st.session_state.get("flood_before") is not None:
            execute_flood_analysis_pipeline()

        if st.session_state.get("cloud_target") is None and st.session_state.get("cloud_samples"):
            c_item = st.session_state["cloud_samples"][0]
            load_cloud_sample(c_item["cloudy_path"], c_item.get("clear_path"), c_item["title"], c_item["imagery_type"])
            execute_cloud_removal_pipeline()


# ==============================================================================
# REPORT AND DOWNLOAD CONTROLS
# ==============================================================================
def risk_export_controls(prefix: str):
    r_res = st.session_state["risk_results"]
    r_meta = st.session_state.get("risk_meta") or {}
    r_geo = r_res.get("geospatial_context", {})
    if st.button("Create PDF report", icon=":material/description:", key=f"{prefix}_gen_risk", width="stretch"):
        with st.spinner("Creating report…"):
            st.session_state["risk_pdf_bytes"] = generate_flood_risk_pdf_report(
                risk_results=r_res,
                filename_input=r_meta.get("filename", "satellite_capture.png"),
                location_name=r_res.get("location_name") or r_geo.get("location_name") or "Observation Area",
                acquisition_date=r_res.get("acquisition_date") or r_geo.get("acquisition_date") or "Unspecified date",
                imagery_type=r_res.get("sensor") or "Optical Satellite",
            )
    if st.session_state.get("risk_pdf_bytes"):
        st.download_button(
            "Download PDF report",
            data=st.session_state["risk_pdf_bytes"],
            file_name="Flood_Risk_Assessment_Report.pdf",
            mime="application/pdf",
            icon=":material/download:",
            type="primary",
            width="stretch",
            key=f"{prefix}_dl_risk_pdf",
        )
    st.download_button(
        "Risk overlay (PNG)",
        data=lambda: convert_array_to_bytes(r_res["risk_overlay"], "PNG"),
        file_name="floodvision_risk_overlay.png",
        mime="image/png",
        icon=":material/download:",
        width="stretch",
        key=f"{prefix}_dl_risk_overlay",
    )
    st.download_button(
        "Water mask (PNG)",
        data=lambda: convert_array_to_bytes(r_res["water_mask"], "PNG"),
        file_name="floodvision_water_bodies.png",
        mime="image/png",
        icon=":material/download:",
        width="stretch",
        key=f"{prefix}_dl_risk_water",
    )


def cloud_export_controls(prefix: str):
    c_res = st.session_state["cloud_results"]
    det = c_res["detection"]
    rest = c_res["restoration"]
    restored_img = rest.get("declouded_image", rest.get("declouled_image"))
    if st.button("Create PDF report", icon=":material/description:", key=f"{prefix}_gen_cloud", width="stretch"):
        with st.spinner("Creating report…"):
            st.session_state["cloud_pdf_bytes"] = generate_cloud_removal_pdf_report(
                cloud_results=rest,
                cloudy_image=st.session_state.get("cloud_target"),
                declouled_image=restored_img,
                cloud_mask=det.get("cloud_mask"),
                shadow_mask=det.get("shadow_mask"),
                aligned_reference=rest.get("aligned_reference"),
                filename_cloudy=(st.session_state.get("cloud_target_meta") or {}).get("filename", "cloudy.png"),
                filename_reference=(st.session_state.get("cloud_reference_meta") or {}).get("filename", "clear.png"),
            )
    if st.session_state.get("cloud_pdf_bytes"):
        st.download_button(
            "Download PDF report",
            data=st.session_state["cloud_pdf_bytes"],
            file_name="Cloud_Removal_Report.pdf",
            mime="application/pdf",
            icon=":material/download:",
            type="primary",
            width="stretch",
            key=f"{prefix}_dl_cloud_pdf",
        )
    st.download_button(
        "Restored image (PNG)",
        data=lambda: convert_array_to_bytes(restored_img, "PNG"),
        file_name="floodvision_restored_image.png",
        mime="image/png",
        icon=":material/download:",
        width="stretch",
        key=f"{prefix}_dl_cloud_img",
    )
    st.download_button(
        "Cloud mask (PNG)",
        data=lambda: convert_array_to_bytes(det["cloud_mask"], "PNG"),
        file_name="floodvision_cloud_mask.png",
        mime="image/png",
        icon=":material/download:",
        width="stretch",
        key=f"{prefix}_dl_cloud_mask",
    )


def change_export_controls(prefix: str):
    f_res = st.session_state["flood_results"]
    if st.button("Create PDF report", icon=":material/description:", key=f"{prefix}_gen_flood", width="stretch"):
        with st.spinner("Creating report…"):
            st.session_state["flood_pdf_bytes"] = generate_pdf_report(
                pipeline_results=f_res,
                filename_before=(st.session_state.get("flood_before_meta") or {}).get("filename", "before.png"),
                filename_after=(st.session_state.get("flood_after_meta") or {}).get("filename", "after.png"),
            )
    if st.session_state.get("flood_pdf_bytes"):
        st.download_button(
            "Download PDF report",
            data=st.session_state["flood_pdf_bytes"],
            file_name="Flood_Differencing_Report.pdf",
            mime="application/pdf",
            icon=":material/download:",
            type="primary",
            width="stretch",
            key=f"{prefix}_dl_flood_pdf",
        )
    st.download_button(
        "Change overlay (PNG)",
        data=lambda: convert_array_to_bytes(f_res["overlay"], "PNG"),
        file_name="floodvision_change_overlay.png",
        mime="image/png",
        icon=":material/download:",
        width="stretch",
        key=f"{prefix}_dl_flood_overlay",
    )


def risk_stat_tiles(stats: dict):
    """Flood risk tiles. Risk classes are shares of land; water is a share of the image."""
    stat_grid([
        ("Higher risk", f"{stats.get('high_risk_percentage', 0.0):.1f}%", "high"),
        ("Moderate", f"{stats.get('moderate_risk_percentage', 0.0):.1f}%", "moderate"),
        ("Lower risk", f"{stats.get('low_risk_percentage', 0.0):.1f}%", "low"),
        ("Water", f"{stats.get('water_percentage', 0.0):.1f}%", "water"),
    ])


# ==============================================================================
# TOP BAR
# ==============================================================================
BRAND_MARK = """
<svg viewBox="0 0 32 32" aria-hidden="true">
    <path d="M5 12c2.700-2.600 5.500-2.600 8.200 0s5.500 2.600 8.200 0 3.700-2.300 5.600-1.600M5 20c2.700-2.600 5.500-2.600 8.200 0s5.500 2.600 8.200 0 3.700-2.300 5.600-1.600" fill="none" stroke="#ffffff" stroke-width="3" stroke-linecap="round"/>
</svg>
"""


def render_top_bar():
    r_samples = st.session_state.get("real_satellite_samples") or []
    is_home = st.session_state["nav"] == "Home"
    done = [
        ("Flood risk", st.session_state.get("risk_results") is not None),
        ("Cloud removal", st.session_state.get("cloud_results") is not None),
        ("Before / after", st.session_state.get("flood_results") is not None),
    ]
    ready_count = sum(1 for _, ready in done if ready)

    with st.container(key="fv_topbar"):
        col_brand, col_nav, col_search, col_actions = st.columns([1.3, 4.1, 2.25, 2.0], gap="small", vertical_alignment="center")
        with col_brand:
            render_html(f'<div class="brand"><span class="brand-mark">{BRAND_MARK}</span><span class="brand-name">FloodVision</span></div>')
        with col_nav:
            with st.container(key="fv_topnav", horizontal=True, gap=None, width="content"):
                for page in NAV_OPTIONS:
                    st.button(
                        page,
                        key=f"nav_{page}",
                        type="primary" if page == st.session_state["nav"] else "secondary",
                        on_click=navigate_to,
                        args=(page,),
                    )
        with col_search:
            if is_home and r_samples:
                current_id = (st.session_state.get("risk_dataset_info") or {}).get("id")
                sample_ids = [s["id"] for s in r_samples]
                with st.container(key="fv_search"):
                    sel_scene = st.selectbox(
                        "Search scenes",
                        sample_ids,
                        index=sample_ids.index(current_id) if current_id in sample_ids else None,
                        format_func=lambda sid: next(s["location_name"] for s in r_samples if s["id"] == sid),
                        placeholder="Your uploaded image",
                        key=f"home_scene_{current_id}",
                        label_visibility="collapsed",
                    )
                if sel_scene is not None and sel_scene != current_id:
                    with st.spinner("Assessing scene…"):
                        select_real_scene(sel_scene, r_samples)
                    st.rerun()
        with col_actions:
            with st.container(key="fv_actions", horizontal=True, gap="small", horizontal_alignment="right", vertical_alignment="center"):
                with st.container(key="fv_upload", width="content"):
                    upload_input("Upload an image", "risk", apply_risk_upload, True, where="topbar", label_visibility="collapsed")
                with st.popover(f"{ready_count} / {len(done)} ready", icon=":material/notifications:"):
                    render_html('<div class="panel-head"><span class="panel-title">This session</span></div>')
                    render_html("".join(
                        f'<div class="status-row"><span>{name}</span>{pill("Ready" if ready else "Not run", ready)}</div>'
                        for name, ready in done
                    ))
                    if ready_count < len(done):
                        if st.button("Run all analyses", icon=":material/play_arrow:", type="primary", width="stretch", key="topbar_run_all"):
                            with st.spinner("Running all analyses…"):
                                run_all_pipelines()
                            st.rerun()
                if st.session_state["nav"] != "Results & Export":
                    st.button(
                        "Export",
                        icon=":material/ios_share:",
                        type="primary",
                        key="topbar_export",
                        on_click=navigate_to,
                        args=("Results & Export",),
                    )


run_pending_work(st.empty())
render_top_bar()
show_upload_error("risk_upload_error")

# ==============================================================================
# PAGE 1: HOME
# ==============================================================================
if st.session_state["nav"] == "Home":
    r_img = st.session_state.get("risk_image")
    r_meta = st.session_state.get("risk_meta") or {}
    geo_meta = r_meta.get("geospatial") or {}

    if st.session_state.get("risk_results") is None and r_img is not None:
        execute_flood_risk_pipeline()
    r_res = st.session_state.get("risk_results")

    if r_res is None:
        page_header("Flood Analytics")
        empty_state("No image loaded", "Upload an image or pick a scene.")
        upload_input("Upload an image", "risk", apply_risk_upload, True, where="home")
    else:
        ctx = r_res.get("geospatial_context", {})
        stats = r_res["statistics"]
        scene_name = r_res.get("location_name") or geo_meta.get("location_name") or r_meta.get("filename") or "Your image"
        date = r_res.get("acquisition_date") or geo_meta.get("acquisition_date") or ""
        h_px, w_px = r_img.shape[:2]
        c_res = st.session_state.get("cloud_results")
        f_res = st.session_state.get("flood_results")
        workflows = [
            {
                "id": "risk",
                "title": "Flood risk",
                "detail": f"{stats.get('high_risk_percentage', 0.0):.1f}% higher risk",
                "ready": True,
                "page": "Flood Analysis",
                "tab": "Flood risk",
            },
            {
                "id": "cloud",
                "title": "Cloud removal",
                "detail": f"{c_res['detection']['cloud_percentage']:.1f}% cloud" if c_res else "Not run",
                "ready": c_res is not None,
                "page": "Cloud Removal",
            },
            {
                "id": "change",
                "title": "Before / after",
                "detail": f"{f_res['statistics']['changed_percentage']:.1f}% changed" if f_res else "Needs two images",
                "ready": f_res is not None,
                "page": "Flood Analysis",
                "tab": "Before / after",
            },
        ]
        lat, lon = ctx.get("latitude"), ctx.get("longitude")
        context_rows = [["Image size", f"{w_px:,} × {h_px:,} px"]]
        if lat is not None and lon is not None:
            context_rows.insert(0, ["Coordinates", format_coords(lat, lon)])
            context_rows.append(["Elevation", context_value(ctx, "elevation_meters", "m")])
            context_rows.append(["7-day rain", context_value(ctx, "recent_rain_7d_mm", "mm")])
        if date:
            context_rows.insert(0, ["Captured", date])
        action = mount_dashboard(
            r_res,
            scene_name=scene_name,
            date=date,
            source_chip="Sample" if st.session_state.get("risk_source") == "sample" else "Your image",
            context=context_rows,
            workflows=workflows,
        )
        if action and action.get("type") == "nav" and action.get("nonce") != st.session_state.get("last_action_nonce"):
            st.session_state["last_action_nonce"] = action.get("nonce")
            navigate_to(action.get("page"), action.get("tab"))
            st.rerun()


# ==============================================================================
# PAGE 2: CLOUD REMOVAL
# ==============================================================================
elif st.session_state["nav"] == "Cloud Removal":
    # The workflow opens on a real result rather than an empty page.
    if st.session_state.get("cloud_target") is None and st.session_state.get("cloud_samples"):
        c_item = st.session_state["cloud_samples"][0]
        load_cloud_sample(c_item["cloudy_path"], c_item.get("clear_path"), c_item["title"], c_item["imagery_type"])
        execute_cloud_removal_pipeline()

    page_header("Cloud Removal")

    col_in, col_view, col_out = st.columns([0.92, 2.5, 0.98], gap="small")

    with col_in:
        with panel("cloud_source", "Image source"):
            cloud_options = [
                (c["title"], c["cloudy_path"], c.get("clear_path"), c["imagery_type"])
                for c in (st.session_state.get("cloud_samples") or [])
            ] + [
                (s["title"], s["image_path"], None, s["imagery_type"])
                for s in (st.session_state.get("real_satellite_samples") or [])
            ]
            current_title = (st.session_state.get("cloud_dataset_info") or {}).get("title")
            option_titles = [o[0] for o in cloud_options]
            sel_cloud_idx = st.selectbox(
                "Sample image",
                range(len(cloud_options)),
                index=option_titles.index(current_title) if current_title in option_titles else None,
                format_func=lambda i: cloud_options[i][0],
                placeholder="Your uploaded image",
                key=f"cloud_sample_select_{current_title}",
            )
            if sel_cloud_idx is not None and option_titles[sel_cloud_idx] != current_title:
                with st.spinner("Detecting clouds and restoring…"):
                    c_title, c_path, c_clear, c_type = cloud_options[sel_cloud_idx]
                    load_cloud_sample(c_path, c_clear, c_title, c_type)
                    execute_cloud_removal_pipeline()
                st.rerun()

            upload_input("Cloudy image", "cloud", apply_cloud_upload)
            using_line(st.session_state.get("cloud_target_meta"))
            upload_input("Clear image of the same area (optional)", "cloud_clear", apply_cloud_reference_upload)
            if st.session_state.get("cloud_source") != "sample" and st.session_state.get("cloud_reference_meta"):
                using_line(st.session_state["cloud_reference_meta"])
                st.button("Remove clear image", key="cloud_clear_remove", on_click=remove_cloud_reference, width="stretch")
            show_upload_error("cloud_upload_error")

        with panel("cloud_controls", "Detection controls", "Live"):
            has_target = st.session_state.get("cloud_target") is not None
            live_control(
                st.slider,
                "Cloud brightness threshold",
                "cloud_bright",
                185,
                execute_cloud_removal_pipeline,
                min_value=140,
                max_value=240,
                disabled=not has_target,
            )
            live_control(
                st.slider,
                "Maximum saturation",
                "cloud_sat",
                70,
                execute_cloud_removal_pipeline,
                min_value=20,
                max_value=120,
                disabled=not has_target,
            )
            live_control(
                st.toggle,
                "Detect cloud shadows",
                "cloud_shadows",
                True,
                execute_cloud_removal_pipeline,
                disabled=not has_target,
            )
            live_control(
                st.toggle,
                "Smooth transition seams",
                "cloud_feather",
                True,
                execute_cloud_removal_pipeline,
                disabled=not has_target,
            )

    c_res = st.session_state.get("cloud_results")
    target_img = st.session_state.get("cloud_target")

    with col_view:
        if target_img is None or c_res is None:
            empty_state("No image loaded", "Upload an image or pick a sample.")
        else:
            det = c_res["detection"]
            rest = c_res["restoration"]
            ref_active = rest.get("aligned_reference") is not None
            mount_compare_viewer(
                "cloud",
                c_res["run_id"],
                target_img,
                rest["declouled_image"],
                det["cloud_mask"],
                det["shadow_mask"],
                label_a="Original, detected areas marked",
                label_b="Restored" if ref_active else "Restored (estimated)",
                short_a="Original",
                short_b="Restored",
                layer1="Clouds",
                layer2="Shadows",
                height=760,
            )

    with col_out:
        if c_res is not None and target_img is not None:
            det = c_res["detection"]
            rest = c_res["restoration"]
            ref_active = rest.get("aligned_reference") is not None
            align_meta = rest.get("alignment_metadata") or {}
            if ref_active:
                rows = [("Filled from", "Clear image")]
                rows.append(("Alignment", f"{align_meta.get('inliers', 0)} matched points" if align_meta.get("success", False) else "Not aligned"))
            else:
                rows = [("Filled from", "Estimated" if det["obscured_pixels"] > 0 else "Nothing to fill")]

            with panel("cloud_results", "Results", f"{c_res['seconds']:.2f} s"):
                stat_grid([
                    ("Cloud cover", f"{det['cloud_percentage']:.1f}%", ""),
                    ("Cloud shadow", f"{det['shadow_percentage']:.1f}%", ""),
                    ("Obscured", f"{det['obscured_percentage']:.1f}%", ""),
                    ("Filled", f"{rest['replacement_percentage']:.1f}%", ""),
                ])
                kv_list(rows)
                if "inpaint_metadata" in rest and det["obscured_pixels"] > 0:
                    note("<b>Estimated fill,</b> not observed ground. Add a clear image for real pixels.", "warn")

            with panel("cloud_export", "Export"):
                cloud_export_controls("cloud")


# ==============================================================================
# PAGE 3: FLOOD ANALYSIS
# ==============================================================================
elif st.session_state["nav"] == "Flood Analysis":
    page_header("Flood Analysis")

    # A link from another page opens its tab once, then the tab bar takes over.
    flood_tab_default = st.session_state.pop("flood_tab_default", None)
    if flood_tab_default in FLOOD_TABS:
        st.session_state["flood_tab"] = flood_tab_default
    f_tab1, f_tab2 = st.tabs(FLOOD_TABS, key="flood_tab", on_change="rerun")

    # --------------------------------------------------------------------------
    # TAB 1: SINGLE-IMAGE FLOOD RISK (PRIMARY WORKFLOW)
    # --------------------------------------------------------------------------
    with f_tab1:
        if f_tab1.open:
            col_in, col_view, col_out = st.columns([0.92, 2.5, 0.98], gap="small")

            with col_in:
                r_samples = st.session_state.get("real_satellite_samples") or []
                with panel("risk_source", "Image source"):
                    if r_samples:
                        current_id = (st.session_state.get("risk_dataset_info") or {}).get("id")
                        sample_ids = [s["id"] for s in r_samples]
                        sel_id = st.selectbox(
                            "Sample scene",
                            sample_ids,
                            index=sample_ids.index(current_id) if current_id in sample_ids else None,
                            format_func=lambda sid: next(s["title"] for s in r_samples if s["id"] == sid),
                            placeholder="Your uploaded image",
                            key=f"risk_sample_select_{current_id}",
                        )
                        if sel_id is not None and sel_id != current_id:
                            with st.spinner("Assessing scene…"):
                                select_real_scene(sel_id, r_samples)
                            st.rerun()
                        if current_id in sample_ids:
                            sel_r = next(s for s in r_samples if s["id"] == current_id)
                            render_html(f'<div class="wf-desc">{esc(sel_r.get("attribution"))}</div>')

                    upload_input("Upload an image", "risk", apply_risk_upload, where="panel")
                    if st.session_state.get("risk_source") == "upload":
                        using_line(st.session_state.get("risk_meta"))

                with panel("risk_controls", "Model controls", "Live"):
                    has_image = st.session_state.get("risk_image") is not None
                    live_control(
                        st.slider,
                        "Riverbank buffer (% of image)",
                        "risk_decay",
                        DEFAULT_DECAY_SHARE * 100,
                        execute_flood_risk_pipeline,
                        min_value=1.0,
                        max_value=20.0,
                        step=0.5,
                        disabled=not has_image,
                    )
                    live_control(
                        st.slider,
                        "Water detection threshold",
                        "risk_water",
                        120,
                        execute_flood_risk_pipeline,
                        min_value=60,
                        max_value=180,
                        step=5,
                        disabled=not has_image,
                    )

                    # Inspect current metadata
                    cur_meta = st.session_state.get("risk_meta") or {}
                    geo_info = cur_meta.get("geospatial") or {}
                    has_gps = bool(geo_info.get("has_gps") and geo_info.get("latitude") is not None and geo_info.get("longitude") is not None)
                    if has_gps:
                        note(format_coords(geo_info.get('latitude'), geo_info.get('longitude')), "ok")
                    else:
                        with st.expander("Location (optional)", icon=":material/location_on:"):
                            live_control(st.text_input, "Place name", "risk_user_loc", geo_info.get("location_name") or "", execute_flood_risk_pipeline, placeholder="Valencia")
                            live_control(st.text_input, "Capture date", "risk_user_date", geo_info.get("acquisition_date") or "", execute_flood_risk_pipeline, placeholder="YYYY-MM-DD")
                            live_control(st.text_input, "Latitude", "risk_user_lat", "", execute_flood_risk_pipeline, placeholder="39.4699")
                            live_control(st.text_input, "Longitude", "risk_user_lon", "", execute_flood_risk_pipeline, placeholder="-0.3763")
                            if (st.session_state.get("p_risk_user_lat") or "").strip() and parse_coordinate("p_risk_user_lat") is None:
                                st.warning("Latitude must be a decimal number, like 39.4699.")
                            if (st.session_state.get("p_risk_user_lon") or "").strip() and parse_coordinate("p_risk_user_lon") is None:
                                st.warning("Longitude must be a decimal number, like -0.3763.")

            r_res = st.session_state.get("risk_results")
            r_img = st.session_state.get("risk_image")
            if r_img is not None and r_res is None:
                execute_flood_risk_pipeline()
                r_res = st.session_state.get("risk_results")

            with col_view:
                if r_img is None or r_res is None:
                    empty_state("No image loaded", "Upload an image or pick a scene.")
                else:
                    r_meta = st.session_state.get("risk_meta") or {}
                    mount_risk_viewer(r_res, scene_name=r_res.get("location_name") or r_meta.get("filename", "your image"), height=760)

            with col_out:
                if r_img is not None and r_res is not None:
                    stats = r_res.get("statistics") or {}
                    geo_ctx = r_res.get("geospatial_context", {})
                    loc_disp = r_res.get("location_name") or geo_ctx.get("location_name")
                    date_disp = r_res.get("acquisition_date") or geo_ctx.get("acquisition_date")

                    with panel("risk_results", "Results", f"{r_res.get('seconds', 0):.2f} s"):
                        risk_stat_tiles(stats)
                        risk_breakdown(stats)
                        rows = [("Image", f"{r_img.shape[1]:,} × {r_img.shape[0]:,} px")]
                        if loc_disp:
                            rows.insert(0, ("Place", esc(loc_disp)))
                        if date_disp:
                            rows.insert(1 if loc_disp else 0, ("Captured", esc(date_disp)))
                        kv_list(rows)

                    with panel("risk_export", "Export"):
                        risk_export_controls("risk")

            note(DISCLAIMER)

    # --------------------------------------------------------------------------
    # TAB 2: BEFORE / AFTER CHANGE DETECTION
    # --------------------------------------------------------------------------
    with f_tab2:
        if f_tab2.open:
            col_in2, col_view2, col_out2 = st.columns([0.92, 2.5, 0.98], gap="small")

            with col_in2:
                with panel("change_source", "Image source"):
                    diff_mode = st.segmented_control(
                        "Image source",
                        ["Sample pair", UPLOAD_MODE],
                        default=param("diff_mode", "Sample pair"),
                        key="diff_mode_radio",
                        label_visibility="collapsed",
                        width="stretch",
                    )
                    if diff_mode:
                        st.session_state["p_diff_mode"] = diff_mode

                    if diff_mode != UPLOAD_MODE:
                        f_samples = st.session_state["flood_samples"]
                        current_pair = (st.session_state.get("flood_dataset_info") or {}).get("title")
                        f_titles = [s["title"] for s in f_samples]
                        sel_f_idx = st.selectbox(
                            "Disaster pair",
                            range(len(f_samples)),
                            index=f_titles.index(current_pair) if current_pair in f_titles else None,
                            format_func=lambda i: f_titles[i],
                            placeholder="Your uploaded images",
                            key=f"diff_sel_pair_{current_pair}",
                        )
                        if sel_f_idx is not None and f_titles[sel_f_idx] != current_pair:
                            with st.spinner("Comparing the two images…"):
                                load_flood_pair(f_samples[sel_f_idx])
                                execute_flood_analysis_pipeline()
                            st.rerun()
                    else:
                        upload_input("Before", "flood_before", apply_pair_upload, "before")
                        if st.session_state.get("flood_dataset_info") is None:
                            using_line(st.session_state.get("flood_before_meta"))
                        upload_input("After", "flood_after", apply_pair_upload, "after")
                        if st.session_state.get("flood_dataset_info") is None:
                            using_line(st.session_state.get("flood_after_meta"))
                    show_upload_error("flood_upload_error")

                with panel("change_controls", "Detection controls", "Live"):
                    diff_ready = st.session_state.get("flood_before") is not None and st.session_state.get("flood_after") is not None
                    use_otsu = live_control(
                        st.toggle,
                        "Set threshold automatically (Otsu)",
                        "change_otsu",
                        False,
                        execute_flood_analysis_pipeline,
                        disabled=not diff_ready,
                    )
                    live_control(
                        st.slider,
                        "Change threshold",
                        "change_threshold",
                        38,
                        execute_flood_analysis_pipeline,
                        min_value=5,
                        max_value=120,
                        disabled=use_otsu or not diff_ready,
                    )
                    live_control(
                        st.slider,
                        "Noise filter size",
                        "change_kernel",
                        5,
                        execute_flood_analysis_pipeline,
                        min_value=3,
                        max_value=15,
                        step=2,
                        disabled=not diff_ready,
                    )
                    live_control(
                        st.slider,
                        "Smallest region (pixels)",
                        "change_min_area",
                        80,
                        execute_flood_analysis_pipeline,
                        min_value=0,
                        max_value=1000,
                        step=10,
                        disabled=not diff_ready,
                    )
                    live_control(st.toggle, "Exclude clouds from statistics", "change_mask_clouds", True, execute_flood_analysis_pipeline, disabled=not diff_ready)
                    live_control(st.toggle, "Align the two images first", "change_align", False, execute_flood_analysis_pipeline, disabled=not diff_ready)

            f_res = st.session_state.get("flood_results")
            if st.session_state.get("flood_before") is not None and st.session_state.get("flood_after") is not None and f_res is None:
                run_pair_pipeline_safely()
                f_res = st.session_state.get("flood_results")

            with col_view2:
                if f_res is None:
                    empty_state("Two images needed", "Add a before and an after image.")
                else:
                    mount_compare_viewer(
                        "change",
                        f_res["run_id"],
                        f_res["before_processed"],
                        f_res["after_processed"],
                        f_res["final_mask"],
                        f_res.get("cloud_mask"),
                        label_a="Before",
                        label_b="After, changes marked",
                        short_a="Before",
                        short_b="After",
                        layer1="Changes",
                        layer2="Clouds",
                        height=760,
                    )

            with col_out2:
                if f_res is not None:
                    d_stats = f_res["statistics"]
                    with panel("change_results", "Results"):
                        stat_grid([
                            ("Changed area", f"{d_stats['changed_percentage']:.2f}%", "high"),
                            ("Regions", f"{d_stats['number_of_regions']:,}", ""),
                            ("Area analysed", f"{d_stats.get('valid_percentage', 100):.1f}%", ""),
                            ("Threshold", f"{f_res.get('effective_threshold', 0):.0f}", ""),
                        ])
                        info = st.session_state.get("flood_dataset_info") or {}
                        if info.get("title"):
                            kv_list([("Pair", esc(info["title"]))])
                    with panel("change_export", "Export"):
                        change_export_controls("change")


# ==============================================================================
# PAGE 4: RESULTS & EXPORT
# ==============================================================================
elif st.session_state["nav"] == "Results & Export":
    page_header("Results &amp; Export")

    col_e1, col_e2, col_e3 = st.columns(3, gap="small")

    with col_e1:
        r_res = st.session_state.get("risk_results")
        with panel("results_risk", "Flood risk", "Ready" if r_res is not None else "Not run"):
            if r_res is not None:
                r_stats = r_res["statistics"]
                r_geo = r_res.get("geospatial_context", {})
                thumbnail(r_res["risk_overlay"], "Flood risk overlay")
                kv_list([
                    ("Image", esc(r_res.get("location_name") or r_geo.get("location_name") or r_res.get("filename") or "Your image")),
                    ("Higher risk", f"{r_stats['high_risk_percentage']:.2f}%"),
                    ("Moderate risk", f"{r_stats['moderate_risk_percentage']:.2f}%"),
                    ("Visible water", f"{r_stats['water_percentage']:.2f}%"),
                ])
                risk_export_controls("hub")
            else:
                empty_state("Not run yet", "Upload an image.")
                st.button("Go to Flood Analysis", key="hub_go_risk", width="stretch", on_click=navigate_to, args=("Flood Analysis", "Flood risk"))

    with col_e2:
        c_res = st.session_state.get("cloud_results")
        with panel("results_cloud", "Cloud removal", "Ready" if c_res is not None else "Not run"):
            if c_res is not None:
                det = c_res["detection"]
                rest = c_res["restoration"]
                thumbnail(rest.get("declouded_image", rest.get("declouled_image")), "Restored image")
                kv_list([
                    ("Cloud cover", f"{det['cloud_percentage']:.2f}%"),
                    ("Cloud shadow", f"{det['shadow_percentage']:.2f}%"),
                    ("Obscured area filled", f"{rest['replacement_percentage']:.2f}%"),
                ])
                cloud_export_controls("hub")
            else:
                empty_state("Not run yet", "Upload an image.")
                st.button("Go to Cloud Removal", key="hub_go_cloud", width="stretch", on_click=navigate_to, args=("Cloud Removal",))

    with col_e3:
        f_res = st.session_state.get("flood_results")
        with panel("results_change", "Before / after", "Ready" if f_res is not None else "Not run"):
            if f_res is not None:
                stats = f_res["statistics"]
                thumbnail(f_res["overlay"], "Change detection overlay")
                kv_list([
                    ("Changed area", f"{stats['changed_percentage']:.2f}%"),
                    ("Area analysed", f"{stats.get('valid_percentage', 100):.2f}%"),
                    ("Separate regions", f"{stats['number_of_regions']:,}"),
                ])
                change_export_controls("hub")
            else:
                empty_state("Not run yet", "Add two images.")
                st.button("Go to Flood Analysis", key="hub_go_change", width="stretch", on_click=navigate_to, args=("Flood Analysis", "Before / after"))


# ==============================================================================
# PAGE 5: ABOUT
# ==============================================================================
elif st.session_state["nav"] == "About":
    render_html("""
    <div class="hero">
        <h1 class="hero-title">Every number comes from the pixels</h1>
        <p class="hero-sub">Upload any image to assess flood risk, remove clouds, or compare before and after.</p>
    </div>
    """)
    st.button("Open a scene  →", key="about_cta", on_click=navigate_to, args=("Home",))

    col_w1, col_w2, col_w3 = st.columns(3, gap="small")
    for col, (ws_key, ws_title, ws_icon, ws_page, ws_tab, ws_desc, ws_steps) in zip(
        (col_w1, col_w2, col_w3),
        (
            (
                "risk", "Flood risk", ":material/water:", "Flood Analysis", "Flood risk",
                "Which land in one image is most exposed to flooding.",
                ["Find open water from colour and texture", "Measure distance from every pixel to water", "Estimate runoff from vegetation and soil", "Combine into a 0–1 score and classify"],
            ),
            (
                "cloud", "Cloud removal", ":material/cloud:", "Cloud Removal", None,
                "Find clouds and their shadows, then fill them from a clear image.",
                ["Mark bright, colourless pixels as cloud", "Mark dark ground beside clouds as shadow", "Align a clear image of the same area", "Copy its pixels into the obscured area"],
            ),
            (
                "change", "Before / after", ":material/layers:", "Flood Analysis", "Before / after",
                "What changed between two images of the same place.",
                ["Match size, and optionally align", "Subtract brightness pixel by pixel", "Threshold and remove noise", "Drop clouds, then count changed regions"],
            ),
        ),
    ):
        with col:
            st.button(ws_title, icon=ws_icon, key=f"wsrow_{ws_key}", width="stretch", on_click=navigate_to, args=(ws_page, ws_tab))
            steps = "".join(f"<li>{step}</li>" for step in ws_steps)
            render_html(f'<div class="how"><p class="wf-desc">{ws_desc}</p><ol class="how-steps">{steps}</ol></div>')

    with st.expander("Method and data sources", expanded=True):
        rows = [
            ("Flood susceptibility", "0.65 · water proximity + 0.35 · surface runoff"),
            ("Water proximity", "exp(-distance to water / buffer)"),
            ("Risk classes", "High ≥ 0.58, Moderate ≥ 0.35, otherwise Lower"),
            ("Vegetation", "GLI = (2G - R - B) / (2G + R + B)"),
            ("Clouds", "Brightness ≥ 185, saturation ≤ 70"),
            ("Cloud shadows", "Brightness ≤ 0.6 · median clear brightness, near a cloud, not water"),
            ("Change", "|before - after| > threshold, then opening and closing"),
        ]
        body = "".join(f"<tr><td>{name}</td><td>{formula}</td></tr>" for name, formula in rows)
        render_html(f"""
        <div class="spec-wrap"><table class="spec"><tbody>{body}</tbody></table></div>
        <div class="wf-desc" style="margin-top:10px">Samples: Copernicus Sentinel-2 (ESA), Landsat 8 (USGS/NASA). Elevation: Open-Elevation. Rainfall: Open-Meteo. {DISCLAIMER}</div>
        """)
