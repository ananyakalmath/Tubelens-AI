"""
Verified constants describing the on-disk TBX11K release at
``data/raw/TBX11K/``.

Every value in this module was confirmed by directly inspecting the actual
dataset files (directory listings, `README.md`, the XML/JSON annotation
files, and the authors' own `code/make_json_anno.py`) — nothing here is
copied from a prior description of TBX11K without verification. Where a
value is an *inference* rather than something read from a dataset-internal
label file, it is explicitly marked as such; see
`outputs/metrics/dataset_inspection_report.txt` for the full evidence trail.

Do not add new "known facts" to this module without pointing at the file(s)
that were actually inspected to confirm them.
"""

from __future__ import annotations

# ------------------------------------------------------------------------------
# Folder-level image categories under imgs/
#
# Verified via `find data/raw/TBX11K/imgs -maxdepth 2` and per-folder counts:
#   imgs/health              3800 PNG   (README: "Healthy")
#   imgs/sick                3800 PNG   (README: "Sick but Non-TB")
#   imgs/tb                   800 PNG   (README: "TB" cases; see note below —
#                                        active/latent/uncertain are NOT
#                                        separated by folder, only by XML box
#                                        category, see TB_BOX_CATEGORY_TO_LABEL)
#   imgs/test                3302 PNG   (README: blind "all_test" set; ground
#                                        truth NOT released, per README.md)
#   imgs/extra/da+db          176       (DA+DB external datasets, train+val
#                                        portion only; no bbox annotations)
#   imgs/extra/mc+shenzhen    400       (Montgomery+Shenzhen external
#                                        datasets, train+val portion only;
#                                        no bbox annotations)
# ------------------------------------------------------------------------------
IMAGE_FOLDERS = {
    "health": "imgs/health",
    "sick": "imgs/sick",
    "tb": "imgs/tb",
    "test": "imgs/test",
    "extra_da_db": "imgs/extra/da+db",
    "extra_mc_shenzhen": "imgs/extra/mc+shenzhen",
}

# ------------------------------------------------------------------------------
# Bounding-box category names as they literally appear in annotations/xml/*.xml
# and annotations/json/*.json ("categories" list), mapped to their clinical
# meaning. This mapping is copied verbatim from the comment block in
# data/raw/TBX11K/code/make_json_anno.py (the dataset authors' own script):
#
#     '''
#     ActiveTuberculosis: Active TB
#     ObsoletePulmonaryTuberculosis: Latent TB
#     PulmonaryTuberculosis: Unknown TB
#     '''
#
# Verified box-category co-occurrence over all 800 XML files in
# annotations/xml/ (one file per imgs/tb/*.png image):
#   630 images -> {ActiveTuberculosis} only
#   139 images -> {ObsoletePulmonaryTuberculosis} only
#   30  images -> {ActiveTuberculosis, ObsoletePulmonaryTuberculosis} (BOTH)
#   1   image  -> no <object> at all (tb1199.xml) -> no box-derived label
#   (category id 3, "PulmonaryTuberculosis" / Unknown TB, has 0 annotated
#   instances in this release)
# ------------------------------------------------------------------------------
TB_BOX_CATEGORY_TO_LABEL = {
    "ActiveTuberculosis": "active_tb",
    "ObsoletePulmonaryTuberculosis": "latent_tb",
    "PulmonaryTuberculosis": "uncertain_tb",  # defined in code, 0 instances observed
}

# COCO category_id -> category name, as read directly from
# annotations/json/TBX11K_trainval.json -> "categories"
COCO_CATEGORY_ID_TO_NAME = {
    1: "ActiveTuberculosis",
    2: "ObsoletePulmonaryTuberculosis",
    3: "PulmonaryTuberculosis",
}

# ------------------------------------------------------------------------------
# Image-level label derived PER imgs/tb/*.png FILE from the set of box
# categories present in its XML annotation. This is the authoritative,
# dataset-verified way to distinguish Active / Latent / co-occurring TB
# within the single "tb" folder (there is no separate folder or label file
# for this). "no_box" images have no annotation-derived label at all —
# they are NOT assumed to be any particular class.
# ------------------------------------------------------------------------------
TB_IMAGE_LABEL_FROM_BOX_SET = {
    frozenset({"ActiveTuberculosis"}): "active_tb",
    frozenset({"ObsoletePulmonaryTuberculosis"}): "latent_tb",
    frozenset({"ActiveTuberculosis", "ObsoletePulmonaryTuberculosis"}): "active_and_latent_tb",
    frozenset(): "no_box_annotation",
}

# ------------------------------------------------------------------------------
# Paper's own reported breakdown (CVPR 2020 paper, text extracted directly
# from the PDF's compressed content streams — see inspection report for the
# exact quoted sentence) of the FULL 1200 TB X-rays (train+val+test
# combined, i.e. before the 400 held out in the blind test set were removed
# from the publicly released imgs/tb/ folder of 800 images):
#   924 active TB, 212 latent TB, 54 active+latent simultaneously, 10
#   uncertain (TB type not recognizable).
# This is reported for context only — it describes the full 1200, not the
# 800 actually present in imgs/tb/. It is NOT used anywhere as a substitute
# for the per-image, per-box verified counts above.
# ------------------------------------------------------------------------------
PAPER_REPORTED_TB_BREAKDOWN_FULL_1200 = {
    "active_tb": 924,
    "latent_tb": 212,
    "active_and_latent_tb": 54,
    "uncertain_tb": 10,
}

# ------------------------------------------------------------------------------
# "extra" external-dataset images (imgs/extra/da+db, imgs/extra/mc+shenzhen)
# carry NO bounding-box annotation and NO explicit label file anywhere in
# this dataset release (verified: no .csv/.json/.txt label manifest exists
# under imgs/extra/). The filename conventions below match the PUBLISHED
# conventions of the original external datasets they were drawn from
# (Jaeger et al. 2014 for Montgomery/Shenzhen; Chauhan et al. 2014 for
# DA/DB) but this mapping is an INFERENCE from filename patterns, not a
# verified dataset-internal label. Treat any label derived from it as
# unverified until cross-checked against the original external dataset
# sources.
# ------------------------------------------------------------------------------
EXTRA_LABEL_INFERENCE_NOTE = (
    "Label inferred from filename convention only (no label file present "
    "in this dataset release). mc+shenzhen: filename suffix '_0'=normal, "
    "'_1'=abnormal/TB. da+db: filename prefix 'n'/'nx'=normal, "
    "'p'/'px'=positive/TB. NOT independently verified against the original "
    "external dataset sources."
)

# Split list files under lists/, exactly as present on disk.
SPLIT_LIST_FILES = {
    "TBX11K_train": "lists/TBX11K_train.txt",
    "TBX11K_val": "lists/TBX11K_val.txt",
    "TBX11K_trainval": "lists/TBX11K_trainval.txt",
    "all_train": "lists/all_train.txt",
    "all_val": "lists/all_val.txt",
    "all_trainval": "lists/all_trainval.txt",
    "all_test": "lists/all_test.txt",
}

# README.md states explicitly: "The ground truth of the testing set will
# not be released, because it is an online competition for computer-aided
# tuberculosis diagnosis." -> all_test.txt lists filenames only, with no
# corresponding label or annotation anywhere in this release.
TEST_GROUND_TRUTH_RELEASED = False

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
