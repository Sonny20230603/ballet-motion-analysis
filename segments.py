import csv
import json
import re
from motion_json import json_target
from captions import named_sections
from collections import deque
from itertools import groupby
from pathlib import Path

import numpy as np

LABELS = ["Extension derrière", "Courus", "Échappés", "Cabriole devant",
          "Grand jeté", "Pirouette", "Sissonne fermée", "Extension seconde",
          "Tour en l’air", "Cabriole derrière", "Waltz step - Balancé"]
JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
UNKNOWN = "동작 미분류"


def knee_angle(points):
    hip, knee, ankle = points
    a, b = hip - knee, ankle - knee
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return np.degrees(np.arccos(np.clip(a @ b / norm, -1, 1))) if norm > 1e-6 else np.nan


def descriptor(seq):
    return np.concatenate([seq.mean(0), seq.std(0), np.abs(np.diff(seq, axis=0)).mean(0)]).ravel()


def observations(folder, aspect, vectors, classes):
    history = deque(maxlen=6)
    previous = None
    next_time = 0
    with (folder / "landmarks.csv").open(encoding="utf-8-sig", newline="") as src:
        for frame, rows in groupby(csv.DictReader(src), key=lambda row: row["frame"]):
            rows = list(rows)
            t = float(rows[0]["seconds"])
            if t + 1e-6 < next_time:
                continue
            next_time = (int((t + 1e-6) * 12) + 1) / 12
            coords = {int(r["landmark_id"]): r for r in rows if r["landmark_id"]}
            label, phases = UNKNOWN, []
            if all(i in coords for i in JOINTS):
                visible = np.array([float(coords[i]["visibility"]) >= .5 for i in JOINTS])
                xy = np.array([[float(coords[i]["x_norm"]) * aspect, float(coords[i]["y_norm"])] for i in JOINTS])
                center = xy[6:8].mean(0)
                scale = np.linalg.norm(xy[:2].mean(0) - center)
                if visible.sum() >= 9 and scale > .01:
                    history.append((xy - center) / scale)
                    if len(history) >= 3:
                        seq = np.array(history)
                        flip = seq[:, [1,0,3,2,5,4,7,6,9,8,11,10]].copy()
                        flip[:,:,0] *= -1
                        dist = np.minimum(abs(vectors-descriptor(seq)).mean(1), abs(vectors-descriptor(flip)).mean(1))
                        best = dist.argmin()
                        if dist[best] < .34:
                            label = LABELS[int(classes[best])]
                    angles = []
                    for side, indices in (("왼쪽", [6,8,10]), ("오른쪽", [7,9,11])):
                        angle = knee_angle(xy[indices]) if visible[indices].all() else np.nan
                        if previous:
                            speed = (angle - previous[1][len(angles)]) / max(t - previous[0], .001)
                            if abs(speed) >= 25:
                                phases.append(side + (" 무릎 펴기" if speed > 0 else " 무릎 굽히기"))
                        angles.append(angle)
                    previous = (t, angles)
                else:
                    history.clear()
                    previous = None
            else:
                history.clear()
                previous = None
            yield int(frame), t, label, tuple(phases)


def export_segments(folder, aspect, last_frame, last_seconds, cues):
    with np.load(Path(__file__).with_name("reference.npz")) as bank:
        samples = list(observations(folder, aspect, bank["vectors"], bank["classes"]))
    # Require three consecutive samples before accepting a new movement.
    labels = [UNKNOWN] * len(samples)
    current, candidate, count = UNKNOWN, None, 0
    for i, (_, _, label, _) in enumerate(samples):
        count = count + 1 if label == candidate else 1
        candidate = label
        labels[i] = current
        if count == 3:
            current = label
            labels[i-2:i+1] = [label] * 3
    def bounds(start, stop):
        end = samples[stop] if stop < len(samples) else (last_frame + 1, last_seconds)
        return dict(start_frame=samples[start][0], end_frame_exclusive=end[0],
                    start_seconds=samples[start][1], end_seconds_exclusive=round(end[1], 6))
    source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    title = source["title"]
    name = re.sub(r"^Ballet Glossary\s*[:|–—-]\s*|\s*[|–—-]\s*Ballet Glossary$", "", title, flags=re.I).strip() or title
    segments = []
    for actions, points in groupby(range(len(samples)), key=lambda i: samples[i][3]):
        run = list(points)
        if actions and len(run) >= 2:
            segments.append(dict(actions=list(actions), **bounds(run[0], run[-1] + 1)))
    candidates = []
    for label, points in groupby(range(len(samples)), key=labels.__getitem__):
        run = list(points)
        if label != UNKNOWN:
            candidates.append(dict(candidate=label, **bounds(run[0], run[-1] + 1)))
    sections = named_sections(cues, name, last_frame + 1, (last_frame + 1) / last_seconds, segments)
    payload = dict(motion_name=name, source=source, screen_named_sections=sections, screen_text=cues, submotions=segments,
                   reference_matches=candidates, landmark_file="../landmarks.csv")
    dest = folder / "analysis"
    dest.mkdir(exist_ok=True)
    path = json_target(dest, name)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
