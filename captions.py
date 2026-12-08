import re
import unicodedata
from difflib import SequenceMatcher


def key(text):
    plain = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in plain if not unicodedata.combining(c))))


def read_cues(video, fps):
    import cv2
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    cap = cv2.VideoCapture(str(video))
    cues = []
    frame = 0
    step = max(1, round(fps / 4))
    try:
        if not cap.isOpened():
            raise ValueError("화면 자막을 읽을 영상을 열 수 없습니다.")
        while cap.grab():
            if frame % step == 0:
                ok, pixels = cap.retrieve()
                if not ok:
                    raise ValueError("자막 프레임을 읽을 수 없습니다.")
                rows, _ = engine(pixels)
                for box, text, confidence in rows or []:
                    normalized = key(text)
                    if len(normalized) < 2 or float(confidence) < .75:
                        continue
                    y = sum(p[1] for p in box) / (4 * pixels.shape[0])
                    match = next((cue for cue in reversed(cues)
                                  if frame - cue["last_frame"] <= step * 2
                                  and abs(y - cue["y"]) < .08
                                  and re.findall(r"\d+", normalized) == re.findall(r"\d+", cue["text"])
                                  and SequenceMatcher(None, normalized, key(cue["text"])).ratio() >= .85), None)
                    if match is None:
                        match = dict(text=text, first_frame=frame, samples=0, y=y, confidence=0.)
                        cues.append(match)
                    match.update(last_frame=frame, samples=match["samples"] + 1)
                    if float(confidence) > match["confidence"]:
                        match.update(text=text, confidence=float(confidence))
            frame += 1
    finally:
        cap.release()
    return [cue for cue in cues if cue["samples"] >= 2]


VOCAB = set("plie pirouette tendu jete battement arabesque attitude assemble balance ballonne ballotte brise cabriole chaine chasse couru courus coupe developpe echappe emboite entrechat extension faille fondu frappe fouette glissade grand allegro adagio pas penche pique port releve retire rond saute sissonne soubresaut soutenu temps tombe tour tours valse waltz".split())


def named_sections(cues, parent, total_frames, fps, phases):
    names = []
    for cue in cues:
        words = key(cue["text"]).split()
        if not words or len(words) > 9 or any(w in words for w in ("copyright", "subscribe", "www", "glossary")):
            continue
        position = any(w in {"position", "positions", "crossed"} for w in words)
        if position or key(cue["text"]) == key(parent) or any(w.rstrip("s") in VOCAB or w in VOCAB for w in words):
            names.append(cue)
    # A title card can disappear while its demonstration continues.
    starts = sorted({cue["first_frame"] for cue in names})
    sections = []
    for i, start in enumerate(starts):
        end = starts[i+1] if i+1 < len(starts) else total_frames
        labels = [cue["text"] for cue in names if cue["first_frame"] == start]
        parts = []
        for phase in phases:
            a, b = max(start, phase["start_frame"]), min(end, phase["end_frame_exclusive"])
            if a < b:
                parts.append(dict(actions=phase["actions"], start_frame=a, end_frame_exclusive=b))
        sections.append(dict(screen_names=labels, start_frame=start, end_frame_exclusive=end,
                             start_seconds=start/fps, end_seconds_exclusive=end/fps, submotions=parts))
    return sections
