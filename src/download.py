"""Download the task clips through the official Pexels API.

Usage:  PEXELS_API_KEY=... python src/download.py
The pexels.com web pages are behind a Cloudflare challenge, so we use the
documented API (https://www.pexels.com/api/documentation/#videos-show).
We pick the 1920x1080 rendition when available (closest to what a drone
pipeline would see after downscaling), otherwise the widest file <= 2160p.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

CLIPS = {
    "trainA": 8968356,   # highway interchange
    "trainB": 5382494,   # rural highway, light traffic
    "trainC": 8457857,   # simple highway, top-down
    "trainD": 3405804,   # urban intersection
    "eval": 32179597,    # city highway, daytime
}
OUT = Path(__file__).resolve().parents[1] / "data" / "videos"


def api_get(url, key):
    req = urllib.request.Request(url, headers={"Authorization": key, "User-Agent": "fourthlaw-test-task"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def pick_file(files):
    vids = [f for f in files if f.get("file_type") == "video/mp4" and f.get("width")]
    exact = [f for f in vids if f["width"] == 1920]
    if exact:
        return max(exact, key=lambda f: f.get("fps") or 0)
    vids = [f for f in vids if f["width"] <= 3840]
    return max(vids, key=lambda f: f["width"])


def main():
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        sys.exit("set PEXELS_API_KEY")
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, vid in CLIPS.items():
        info = api_get(f"https://api.pexels.com/videos/videos/{vid}", key)
        f = pick_file(info["video_files"])
        dst = OUT / f"{name}.mp4"
        meta[name] = {"pexels_id": vid, "url": info.get("url"), "width": f["width"], "height": f["height"],
                      "fps": f.get("fps"), "duration_s": info.get("duration"), "user": info.get("user", {}).get("name")}
        print(name, meta[name])
        if not dst.exists():
            req = urllib.request.Request(f["link"], headers={"User-Agent": "fourthlaw-test-task"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as w:
                w.write(r.read())
    (OUT / "sources.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
