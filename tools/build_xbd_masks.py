import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon


LABEL_MAP = {
    "no-damage": 0,
    "minor-damage": 0,
    "major-damage": 1,
    "destroyed": 1,
}


def _iter_polygons(geom) -> Iterable[Polygon]:
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        for poly in geom.geoms:
            yield poly


def _clip_and_round(coords, width: int, height: int) -> List[Tuple[int, int]]:
    pts = []
    for x, y in coords:
        xi = int(round(min(max(x, 0), width - 1)))
        yi = int(round(min(max(y, 0), height - 1)))
        pts.append((xi, yi))
    return pts


def extract_xy_features(data: dict):
    return data.get("features", {}).get("xy", [])


def get_wkt_string(feature: dict) -> Optional[str]:
    if isinstance(feature.get("wkt"), str):
        return feature["wkt"]
    if isinstance(feature.get("geometry"), dict) and isinstance(feature["geometry"].get("wkt"), str):
        return feature["geometry"]["wkt"]
    return None


def get_subtype(feature: dict) -> Optional[str]:
    props = feature.get("properties", {})
    subtype = props.get("subtype") or props.get("damage") or props.get("damage_subtype")
    if subtype is None:
        return None
    return str(subtype).strip().lower()


def mask_from_json(label_json: str, image_size: Tuple[int, int]) -> Image.Image:
    width, height = image_size
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)

    with open(label_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    for feature in extract_xy_features(data):
        subtype = get_subtype(feature)
        if subtype not in LABEL_MAP:
            continue

        wkt_str = get_wkt_string(feature)
        if not wkt_str:
            continue

        try:
            geom = wkt.loads(wkt_str)
        except Exception:
            continue

        fill_value = 255 if LABEL_MAP[subtype] == 1 else 0
        for poly in _iter_polygons(geom):
            exterior = _clip_and_round(list(poly.exterior.coords), width, height)
            if len(exterior) >= 3:
                draw.polygon(exterior, fill=fill_value)
            for interior in poly.interiors:
                hole = _clip_and_round(list(interior.coords), width, height)
                if len(hole) >= 3:
                    draw.polygon(hole, fill=0)

    return canvas


def infer_image_size(image_path: Optional[str], fallback_size: int) -> Tuple[int, int]:
    if image_path and Path(image_path).exists():
        with Image.open(image_path) as img:
            return img.size
    return (fallback_size, fallback_size)


def process_one(json_path: str, output_path: str, image_size: Tuple[int, int]) -> None:
    mask = mask_from_json(json_path, image_size)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    mask.save(output_path)


def batch_process(labels_dir: str, output_dir: str, images_dir: Optional[str], fallback_size: int) -> None:
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(labels_dir.rglob("*.json"))
    if not json_files:
        raise RuntimeError(f"No JSON files found in {labels_dir}")

    for json_file in json_files:
        stem = json_file.stem
        image_path = None
        if images_dir:
            for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
                candidate = Path(images_dir) / f"{stem}{ext}"
                if candidate.exists():
                    image_path = str(candidate)
                    break

        size = infer_image_size(image_path, fallback_size)
        out_path = output_dir / f"{stem}.png"
        process_one(str(json_file), str(out_path), size)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert xBD JSON labels to binary damage masks.")
    parser.add_argument("--labels_dir", type=str, required=True, help="Directory containing xBD JSON labels.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save binary masks.")
    parser.add_argument("--images_dir", type=str, default="", help="Optional directory of reference images for size inference.")
    parser.add_argument("--fallback_size", type=int, default=1024, help="Used if no reference image is found.")
    args = parser.parse_args()

    batch_process(args.labels_dir, args.output_dir, args.images_dir or None, args.fallback_size)
