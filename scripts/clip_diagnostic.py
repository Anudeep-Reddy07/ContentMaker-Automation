"""Non-production mixed media diagnostic using a recovered Phase 1 accepted asset."""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import ImageDraw

from scripts.run_phase5 import caption, images, sha, visual
from scripts.run_phase6 import rights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    m = next(
        m
        for m in json.loads(args.manifest.read_text())
        if m["content_sha256"] == sha(args.clip) and m["decision"] == "accepted"
    )
    credit = rights(m)
    # Select seconds 2..4 of the source. Keep a genuine still of the same vent.
    trimmed = args.out / "excerpt.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            "2",
            "-i",
            str(args.clip),
            "-t",
            "2",
            "-an",
            "-c:v",
            "ffv1",
            str(trimmed),
        ],
        check=True,
        timeout=60,
    )
    target = args.out / "mixed-diagnostic.mp4"
    dims = (360, 640)
    motion = {"preset": "none", "max_scale": 1, "pan_fraction": 0}
    group = {"tokens": ["Brimstone", "Vent"], "max_lines": 2, "emphasis_indices": [0, 1]}
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "360x640",
        "-pix_fmt",
        "rgb24",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(target),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for n, im in enumerate(images(trimmed, "video", 45)):
            if n == 0:
                im.save(args.out / "still.png")
            from PIL import Image

            frame = visual(im, dims, motion, 0, Image.new("RGB", dims, "#112229"))
            caption(frame, group, int(n >= 22), n % 22, args.font, "#88eeee")
            ImageDraw.Draw(frame).text(
                (12, 610), "Diagnostic / NOAA Ocean Exploration", fill="white"
            )
            enc.stdin.write(frame.tobytes())
        for im in images(args.out / "still.png", "image", 15):
            frame = visual(im, dims, motion, 0, Image.new("RGB", dims, "#112229"))
            caption(frame, group, 1, 3, args.font, "#88eeee")
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait(timeout=60):
            raise ValueError("encoder failure")
    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(target)]
        )
    )["streams"]
    if (
        len(streams) != 1
        or streams[0]["nb_frames"] != "60"
        or streams[0]["avg_frame_rate"] != "30/1"
    ):
        raise ValueError("unexpected diagnostic stream")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(target), "-f", "null", "-"],
        check=True,
        timeout=60,
    )
    trimmed.unlink()
    (args.out / "diagnostic.json").write_text(
        json.dumps(
            dict(
                production=False,
                selection="Phase 1 accepted video; manual diagnostic scene plan",
                credit=credit,
                frames=60,
                clip_frames=45,
                mp4_sha256=sha(target),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
