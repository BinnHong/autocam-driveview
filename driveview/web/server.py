"""Local Reality View server. Each input creates a new scene in one call."""

import argparse
import base64
import io
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image
from scipy.spatial.transform import RigidTransform

from driveview.datasets.calibration import Pinhole
from driveview.datasets.kitti import DATA, sample
from driveview.rendering.reality import (
    D_ELEVATION,
    DEFAULT_ELEVATION,
    Camera,
    d_view_eye,
    reconstruct,
    render,
)

ANGLE_MOVIES = {
    "/angles/D-H4-5s.mp4",
    "/angles/D-H4-quality-5s.mp4",
    "/angles/motion-1s.mp4",
    "/angles/history-1s.mp4",
}


def packet(data):
    if not isinstance(data, dict):
        raise TypeError("Expected a sensor frame object")
    cameras = []
    for item in data.get("cameras", []):
        with Image.open(
            io.BytesIO(base64.b64decode(item["image"], validate=True))
        ) as image:
            if image.width * image.height > 12_000_000:
                raise ValueError("Image exceeds 12 MP")
            rgb = np.asarray(image.convert("RGB"))
        model = Pinhole(rgb.shape[1], rgb.shape[0], item["K"])
        cameras.append(
            Camera(rgb, model, RigidTransform.from_matrix(item["camera_to_ego"]))
        )
    return reconstruct(data["timestamp_us"], data["xyz"], data["intensity"], cameras)


class Session:
    def __init__(self, frames=None, driving=False):
        self.lock = Lock()
        self.frames = frames
        self.driving = driving
        self.scene = None
        self.source = ""
        self.revision = 0
        self.ended = False
        self.render_lock = Lock()
        self.last_render = None

    def default_pitch(self, style):
        return D_ELEVATION if self.frames is not None and style in ("hybrid", "road", "observed", "photo") else DEFAULT_ELEVATION

    def png(self, frame, yaw, pitch, style):
        with self.render_lock:
            if pitch is None:
                pitch = self.default_pitch(style)
            key = (yaw, pitch, style)
            if self.last_render is not None:
                cached_frame, cached_key, png = self.last_render
                if cached_frame is frame and cached_key == key:
                    return png
            output = io.BytesIO()
            eye = d_view_eye(frame, yaw, pitch) if self.frames is not None and style in ("hybrid", "road", "observed", "photo") else None
            render(frame, yaw, pitch, style=style, eye_position=eye).save(output, format="PNG")
            png = output.getvalue()
            self.last_render = (frame, key, png)
            return png

    def status(self):
        frame = self.scene
        return {
            "revision": self.revision,
            "source": self.source,
            "photo_pitch": self.default_pitch("hybrid"),
            "mode": "PAI" if self.frames is not None else "KITTI",
            "ended": self.ended,
            "driving": self.driving if frame is None else frame.driving is not None,
            "camera_overlay": (self.driving if frame is None else bool(frame.cameras and frame.driving)),
            "actors": len(frame.driving.objects) if frame and frame.driving else 0,
            "lanes": len(frame.driving.lanes) if frame and frame.driving else 0,
            "timestamp_us": frame.timestamp_us if frame else None,
            "previous_scans": len(frame.history) if frame else 0,
            "returns": frame.returns if frame else 0,
            "colored": frame.textured if frame else 0,
        }


class Handler(BaseHTTPRequestHandler):
    def angle_movie(self, path):
        folder = getattr(self.server, "gallery", None)
        if folder is None or path not in ANGLE_MOVIES:
            return self.send_error(404)
        asset = folder / path.rsplit("/", 1)[1]
        if not asset.is_file():
            return self.send_error(404)
        size = asset.stat().st_size
        start, stop, status = 0, size - 1, 200
        # Mobile video players use byte ranges for probing, replay and seeking.
        match = re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", self.headers.get("Range", ""))
        if match and any(match.groups()):
            first, last = match.groups()
            if first:
                start = int(first)
                stop = min(int(last), stop) if last else stop
            else:
                start = max(size - int(last), 0)
            if start > stop:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(stop - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
        self.end_headers()
        if self.command == "GET":
            with asset.open("rb") as file:
                file.seek(start)
                self.wfile.write(file.read(stop - start + 1))

    def do_HEAD(self):
        self.angle_movie(urlsplit(self.path).path)

    def send(self, code, content, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, code, data):
        self.send(code, json.dumps(data).encode(), "application/json")

    def image(self, frame, yaw=0, pitch=None, style="hybrid"):
        self.send(200, self.server.session.png(frame, yaw, pitch, style), "image/png")

    def do_GET(self):
        request = urlsplit(self.path)
        session = self.server.session
        if request.path == "/":
            self.send(
                200,
                Path(__file__).with_name("viewer.html").read_bytes(),
                "text/html; charset=utf-8",
            )
        elif request.path in ANGLE_MOVIES:
            self.angle_movie(request.path)
        elif request.path == "/angles" or request.path.startswith("/angles/"):
            folder = getattr(self.server, "gallery", None)
            name = request.path.removeprefix("/angles").strip("/")
            if folder is None:
                self.send_error(404)
            elif not name:
                self.send(200, (folder / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif re.fullmatch(r"([ABC][123]|[DEF])-H[024]\.jpg|(sheet|higher|E-H10|D-H4-quality-compare)\.jpg|(sheet|previous)\.pdf", name):
                asset = folder / name
                if not asset.is_file():
                    return self.send_error(404)
                self.send(200, asset.read_bytes(), "image/jpeg" if name.endswith(".jpg") else "application/pdf")
            else:
                self.send_error(404)
        elif request.path == "/status":
            with session.lock:
                status = session.status()
                status["angle_gallery"] = getattr(self.server, "gallery", None) is not None
            self.send_json(200, status)
        elif request.path == "/view.png":
            with session.lock:
                frame = session.scene
            if frame is None:
                return self.send_json(409, {"error": "Waiting for first frame"})
            query = parse_qs(request.query)
            try:
                style = query.get("style", ["hybrid"])[0]
                yaw, pitch = [
                    float(query.get(key, [default])[0])
                    for key, default in [("yaw", 0), ("pitch", session.default_pitch(style))]
                ]
                if style in ("camera", "driving") and frame.driving is None:
                    raise ValueError("No driving perception for this frame")
                if style == "camera" and not frame.cameras:
                    raise ValueError("No camera exposure for this frame")
                if style not in ("hybrid", "road", "observed", "photo", "points", "driving", "camera", "scan"):
                    raise ValueError("Unknown render style")
                if not np.isfinite([yaw, pitch]).all() or not 2 <= pitch <= 89:
                    raise ValueError("Invalid angle")
            except ValueError as error:
                return self.send_json(400, {"error": str(error)})
            self.image(frame, yaw, pitch, style)
        else:
            self.send_error(404)

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path not in ("/next", "/frame"):
            return self.send_error(404)
        session = self.server.session
        try:
            style = parse_qs(request.query).get("style", ["hybrid"])[0]
            driving = session.driving and request.path == "/next"
            if style not in ("hybrid", "road", "observed", "photo", "points", "scan") and not (style in ("driving", "camera") and driving):
                raise ValueError("Unsupported render style for this input")
            data = None
            if request.path == "/frame":
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 32_000_000:
                    return self.send_json(
                        413, {"error": "Expected a JSON frame of at most 32 MB"}
                    )
                data = json.loads(self.rfile.read(size))
            with session.lock:
                if request.path == "/frame":
                    frame, source = packet(data), "Live input"
                elif session.frames is None:
                    frame, source = sample(), "KITTI · 000008"
                else:
                    try:
                        frame = next(session.frames)
                    except StopIteration:
                        session.ended = True
                        return self.send_json(410, {"error": "End of clip"})
                    source = "NVIDIA PAI"
                session.scene, session.source = frame, source
                session.revision += 1
            if style == "camera" and not frame.cameras:
                return self.send_json(409, {"error": "No camera exposure for this scan"})
            self.image(frame, style=style)
        except (
            ValueError,
            TypeError,
            KeyError,
            OSError,
            np.linalg.LinAlgError,
        ) as error:
            self.send_json(400, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--clip")
    parser.add_argument("--gallery", type=Path, help="Serve the prepared angle comparison at /angles/")
    args = parser.parse_args()
    if bool(args.clip) != bool(args.data):
        parser.error("--clip and --data must be used together")
    if args.gallery and not (args.gallery / "index.html").is_file():
        parser.error("--gallery must contain an index.html")
    frames = None
    driving = False
    if args.data:
        from driveview.datasets.pai import clip_frames
        from driveview.perception.tracking import MODEL, Perception

        driving = MODEL.is_file()
        frames = clip_frames(args.data, args.clip, Perception() if driving else None)
    with ThreadingHTTPServer(("0.0.0.0", args.port), Handler) as http:
        http.gallery = args.gallery
        http.session = Session(frames, driving)
        if frames is None and (DATA / "000008.bin").is_file():
            http.session.scene = sample()
            http.session.source = "KITTI · 000008"
            http.session.revision = 1
        http.serve_forever()


if __name__ == "__main__":
    main()
