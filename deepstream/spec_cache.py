"""
Union-prompt spec cache: multiple cameras can have different prompts/classes,
but they all use ONE SHARED engine baked with the UNION of every class
currently needed -- this fits how nvinfer batches multiple sources through
one model. Post-processing (in ds9_set_classes.py) filters detections back down to
the classes each individual camera actually wants, by cls_id.

engine_dir for a given union gets a stable name (classes sorted + normalized)
so the same set of classes always maps to the same folder, regardless of
which camera declared them first.
"""
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
import config

EXPORT = os.path.join(_ROOT, "export.py")


def union_classes(camera_prompts):
    """camera_prompts: dict cam_id -> list[str] classes (can be empty -> ["object"]).
    Returns (union_sorted, cam_to_cls_ids) -- the union, stably sorted, plus a
    mapping of each camera to its list of cls_id (index into the union) it
    needs to filter for."""
    seen = set()
    for classes in camera_prompts.values():
        for c in (classes or ["object"]):
            seen.add(c.strip())
    union_sorted = sorted(seen)

    cam_to_cls_ids = {}
    for cam_id, classes in camera_prompts.items():
        classes = classes or ["object"]
        cam_to_cls_ids[cam_id] = [union_sorted.index(c.strip()) for c in classes]

    return union_sorted, cam_to_cls_ids


def engine_dir_for(union_classes_sorted, export_cfg):
    return config.engine_dir(export_cfg, union_classes_sorted)


def is_spec_ready(engine_dir):
    return os.path.exists(os.path.join(engine_dir, "sam3.engine"))


def ensure_spec(union_classes_sorted, export_cfg):
    """Return engine_dir, building it via export.py with the export config (classes = the union) if not already present."""
    engine_dir = engine_dir_for(union_classes_sorted, export_cfg)
    if is_spec_ready(engine_dir):
        print(f"[spec_cache] already available: {engine_dir}")
        return engine_dir

    print(f"[spec_cache] not yet specialized, building: classes={union_classes_sorted} "
          f"from {export_cfg['path']} ...")
    cmd = [sys.executable, EXPORT, export_cfg["path"], "--set", "classes=" + ",".join(union_classes_sorted)]
    subprocess.run(cmd, check=True, cwd=_ROOT)

    if not is_spec_ready(engine_dir):
        raise RuntimeError(f"export.py finished but no engine found at {engine_dir}")
    print(f"[spec_cache] build done: {engine_dir}")
    return engine_dir


if __name__ == "__main__":
    camera_prompts = {
        0: ["truck"],
        1: ["person"],
        2: ["dog", "person"],
        3: [],
    }
    union, cam_map = union_classes(camera_prompts)
    print("union classes:", union)
    print("cam -> cls_ids:", cam_map)
    engine_dir = engine_dir_for(union, config.read(os.path.join(_ROOT, "configs", "set_classes.txt")))
    print("engine_dir:", engine_dir)
