# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["yt-dlp", "mediapipe>=0.10.21", "opencv-python", "rapidocr-onnxruntime>=1.3,<2"]
# ///
import csv
import json
import sys
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from yt_dlp import YoutubeDL
from motion_json import ensure_json
from segments import export_segments
from captions import read_cues

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "pose_landmarker_full.task"
OUTPUT = ROOT / "results"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"


def export_pose(video, target):
    cap = cv2.VideoCapture(str(video))
    temporary = target.with_suffix(".partial")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < 1000:
            raise ValueError("영상의 프레임 속도를 읽을 수 없습니다.")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
        )
        with vision.PoseLandmarker.create_from_options(options) as detector, temporary.open(
            "w", newline="", encoding="utf-8-sig"
        ) as output:
            writer = csv.writer(output)
            writer.writerow(["frame", "seconds", "landmark_id", "x_norm", "y_norm", "z_relative", "visibility"])
            frame = 0
            while True:
                ok, pixels = cap.read()
                if not ok:
                    break
                seconds = frame / fps
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(image, round(seconds * 1000))
                if result.pose_landmarks:
                    for index, point in enumerate(result.pose_landmarks[0]):
                        writer.writerow([frame, round(seconds, 6), index, point.x, point.y, point.z, point.visibility])
                else:
                    writer.writerow([frame, round(seconds, 6), "", "", "", "", ""])
                frame += 1
            if not frame:
                raise ValueError("영상 프레임을 읽을 수 없습니다.")
        temporary.replace(target)
    finally:
        cap.release()
        temporary.unlink(missing_ok=True)


def write_motion_files(folder, video):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        aspect = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    finally:
        cap.release()
    print("화면에서 동작 이름 읽는 중", flush=True)
    cues = read_cues(video, fps)
    export_segments(folder, aspect, frames - 1, frames / fps, cues)
    ensure_json(folder)


def main(url):
    if urlparse(url).hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        raise ValueError("유튜브 영상 또는 재생목록 주소를 입력하세요.")
    with YoutubeDL({"extract_flat": "in_playlist", "skip_download": True}) as listing:
        info = listing.extract_info(url, download=False)
    entries = info.get("entries", [info])
    OUTPUT.mkdir(exist_ok=True)
    if not MODEL.exists():
        partial = MODEL.with_suffix(".download")
        urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL)
    failures = 0
    for item in entries:
        try:
            video_id = item["id"]
            folder = OUTPUT / video_id
            folder.mkdir(exist_ok=True)
            target = folder / "landmarks.csv"
            if target.exists():
                write_motion_files(folder, next(folder.glob("video.*")))
                continue
            source = "https://www.youtube.com/watch?v=" + video_id
            with YoutubeDL({"format": "bestvideo[ext=mp4]/best[ext=mp4]/best", "noplaylist": True,
                            "outtmpl": str(folder / "video.%(ext)s")}) as downloader:
                details = downloader.extract_info(source, download=True)
                video = Path(downloader.prepare_filename(details))
            (folder / "source.json").write_text(json.dumps(
                {"video_id": video_id, "title": details["title"], "url": source},
                ensure_ascii=False, indent=2), encoding="utf-8")
            export_pose(video, target)
            write_motion_files(folder, video)
            print(target, flush=True)
        except Exception as exc:
            failures += 1
            print(f"{(item or {}).get('title', '?')}: {exc}", file=sys.stderr)
    return int(failures > 0)


if __name__ == "__main__":
    address = sys.argv[1] if len(sys.argv) > 1 else input("유튜브 주소: ")
    raise SystemExit(main(address.strip()))
