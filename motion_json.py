import csv
import json
import os
import re
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile


def json_target(folder, title):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title).strip()[:100].rstrip(". ") or folder.name
    if stem.split(".")[0].upper() in {"SOURCE", "CON", "PRN", "AUX", "NUL", *(f"{p}{n}" for p in ("COM", "LPT") for n in "123456789¹²³")}:
        stem = "_" + stem
    return folder / (stem + ".json")


def ensure_json(folder):
    source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    target = json_target(folder, source["title"])
    if target.is_file():
        return target
    with NamedTemporaryFile(dir=folder, delete=False, suffix=".tmp", mode="w", encoding="utf-8") as out:
        temporary = Path(out.name)
    try:
        with temporary.open("w", encoding="utf-8") as out, (folder / "landmarks.csv").open(encoding="utf-8-sig", newline="") as inp:
            header = {"video_title": source["title"], "video_id": source["video_id"], "url": source["url"]}
            out.write(json.dumps(header, ensure_ascii=False)[:-1] + ',"frames":[\n')
            for index, (frame, rows) in enumerate(groupby(csv.DictReader(inp), key=lambda row: row["frame"])):
                samples = list(rows)
                landmarks = [
                    {"id": int(row["landmark_id"]), **{k: float(row[k]) for k in ("x_norm", "y_norm", "z_relative", "visibility")}}
                    for row in samples if row["landmark_id"]
                ]
                if index:
                    out.write(",\n")
                json.dump({"frame": int(frame), "seconds": float(samples[0]["seconds"]), "landmarks": landmarks}, out, allow_nan=False)
            out.write("\n]}\n")
        os.replace(temporary, target)
        return target
    finally:
        temporary.unlink(missing_ok=True)
