"""
Annotation parsing and validation for TBX11K.

Handles both annotation formats actually present on disk:
  - annotations/xml/*.xml  — one Pascal-VOC-style file per imgs/tb/*.png
    image, with box coordinates in the ORIGINAL (pre-resize) image
    resolution declared in each file's own <size> tag.
  - annotations/json/*.json — MSCOCO-style files generated from the XML by
    data/raw/TBX11K/code/make_json_anno.py, with box coordinates already
    rescaled into the released images' actual 512x512 resolution.

These two coordinate spaces are NOT interchangeable. Bounding-box
validation against the actual on-disk PNGs (which are 512x512, verified in
the image inventory) must use the JSON boxes, not the raw XML boxes.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.dataset.tbx11k_constants import TB_IMAGE_LABEL_FROM_BOX_SET
from src.utils.logging_utils import get_logger

logger = get_logger("src.dataset.annotations", log_to_file=False)


@dataclass
class XmlAnnotation:
    image_stem: str               # e.g. "tb0660"
    xml_declared_width: int
    xml_declared_height: int
    box_categories: list[str]     # category name per <object>, in file order
    box_coords_xyxy: list[tuple[int, int, int, int]]  # original-resolution pixel coords
    difficult_flags: list[int]
    image_label: str              # derived via TB_IMAGE_LABEL_FROM_BOX_SET
    boxes_within_declared_size: list[bool]


def parse_xml_dir(xml_dir: Path) -> dict[str, XmlAnnotation]:
    """Parse every *.xml file in xml_dir into an XmlAnnotation, keyed by image stem."""
    results: dict[str, XmlAnnotation] = {}
    for xml_path in sorted(xml_dir.glob("*.xml")):
        try:
            tree = ET.parse(xml_path)
        except ET.ParseError as exc:
            logger.error("Malformed XML annotation: %s (%s)", xml_path, exc)
            continue
        root = tree.getroot()
        size_node = root.find("size")
        decl_w = int(size_node.find("width").text) if size_node is not None else -1
        decl_h = int(size_node.find("height").text) if size_node is not None else -1

        categories: list[str] = []
        coords: list[tuple[int, int, int, int]] = []
        difficults: list[int] = []
        within_bounds: list[bool] = []

        for obj in root.findall("object"):
            name = obj.find("name").text
            bnd = obj.find("bndbox")
            xmin = int(bnd.find("xmin").text)
            ymin = int(bnd.find("ymin").text)
            xmax = int(bnd.find("xmax").text)
            ymax = int(bnd.find("ymax").text)
            difficult_el = obj.find("difficult")
            difficult = int(difficult_el.text) if difficult_el is not None else 0

            categories.append(name)
            coords.append((xmin, ymin, xmax, ymax))
            difficults.append(difficult)
            valid_box = (
                0 <= xmin < xmax <= decl_w
                and 0 <= ymin < ymax <= decl_h
            )
            within_bounds.append(valid_box)

        image_label = TB_IMAGE_LABEL_FROM_BOX_SET.get(
            frozenset(categories), "unmapped_category_combination"
        )

        stem = xml_path.stem
        results[stem] = XmlAnnotation(
            image_stem=stem,
            xml_declared_width=decl_w,
            xml_declared_height=decl_h,
            box_categories=categories,
            box_coords_xyxy=coords,
            difficult_flags=difficults,
            image_label=image_label,
            boxes_within_declared_size=within_bounds,
        )
    logger.info("Parsed %d XML annotation files from %s", len(results), xml_dir)
    return results


@dataclass
class CocoAnnotationSet:
    images_by_id: dict[int, dict]          # image_id -> image dict (file_name, width, height, ...)
    annotations_by_image_id: dict[int, list[dict]]  # image_id -> list of annotation dicts
    categories: dict[int, str]             # category_id -> name
    file_name_to_image_id: dict[str, int]


def load_coco_json(json_path: Path) -> CocoAnnotationSet:
    with open(json_path, "r") as f:
        data = json.load(f)

    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    images_by_id = {im["id"]: im for im in data.get("images", [])}
    file_name_to_image_id = {im["file_name"]: im["id"] for im in data.get("images", [])}

    annotations_by_image_id: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        annotations_by_image_id.setdefault(ann["image_id"], []).append(ann)

    logger.info(
        "Loaded COCO json %s: %d images, %d annotations, categories=%s",
        json_path.name, len(images_by_id), sum(len(v) for v in annotations_by_image_id.values()),
        categories,
    )
    return CocoAnnotationSet(
        images_by_id=images_by_id,
        annotations_by_image_id=annotations_by_image_id,
        categories=categories,
        file_name_to_image_id=file_name_to_image_id,
    )


def validate_coco_boxes_against_actual_size(
    coco: CocoAnnotationSet, actual_size_by_relpath: dict[str, tuple[int, int]]
) -> list[dict]:
    """Check every COCO bbox against the REAL on-disk image dimensions.

    `actual_size_by_relpath` maps a file_name (as stored in the COCO json,
    e.g. "tb/tb0660.png") to the (width, height) actually measured from the
    PNG on disk (from the image inventory), not the dimension declared
    inside the json itself — the json's own declared width/height is also
    checked for self-consistency but is not trusted blindly.

    Returns a list of issue dicts for any bbox that is missing a matching
    image, declares a size inconsistent with the real file, or whose box
    coordinates fall outside the real image bounds.
    """
    issues: list[dict] = []
    for image_id, anns in coco.annotations_by_image_id.items():
        image_entry = coco.images_by_id.get(image_id)
        if image_entry is None:
            issues.append({"image_id": image_id, "issue": "annotation references missing image_id"})
            continue
        file_name = image_entry["file_name"]
        json_w, json_h = image_entry.get("width"), image_entry.get("height")
        real_size = actual_size_by_relpath.get(file_name)

        if real_size is None:
            issues.append({
                "image_id": image_id, "file_name": file_name,
                "issue": "annotated image not found on disk",
            })
            continue

        real_w, real_h = real_size
        if (json_w, json_h) != (real_w, real_h):
            issues.append({
                "image_id": image_id, "file_name": file_name,
                "issue": f"json-declared size ({json_w}x{json_h}) != actual on-disk size ({real_w}x{real_h})",
            })

        for ann in anns:
            x, y, w, h = ann["bbox"]
            if x < 0 or y < 0 or (x + w) > real_w or (y + h) > real_h or w <= 0 or h <= 0:
                issues.append({
                    "image_id": image_id, "file_name": file_name,
                    "issue": f"bbox {ann['bbox']} falls outside actual image bounds "
                             f"({real_w}x{real_h}) or has non-positive size",
                })
    return issues
