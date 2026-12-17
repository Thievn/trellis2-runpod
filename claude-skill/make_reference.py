#!/usr/bin/env python3
"""Generate a single 3/4-view hero reference image with Grok Imagine, ready for TRELLIS.2.

Standard library only. Needs XAI_API_KEY in the environment.
Optional XAI_IMAGE_MODEL (default grok-imagine-image-2.0).

Example:
  python make_reference.py "a mossy stone treasure chest with iron bands and a glowing keyhole" \
      --style "stylized Roblox game asset, chunky shapes" --out refs/chest.png
"""
import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request

API = "https://api.x.ai/v1/images/generations"

TEMPLATE = (
    "A single {subject}, {style}. "
    "Three-quarter view from slightly above (about 30 degrees to the side, 15 degrees down), "
    "the whole object fully in frame with a small margin on every side, centered, nothing cropped. "
    "Plain solid light-gray seamless studio background, soft even studio lighting from the front, "
    "no harsh shadows, no cast shadow on the ground, no floor, no props, no scenery, no text, no watermark. "
    "One object only, not a turnaround sheet, not multiple views, not a collage. "
    "Clear readable silhouette, crisp detailed surface materials and colors."
)


def main():
    p = argparse.ArgumentParser(description="Grok Imagine -> one clean 3/4-view reference image for image-to-3D")
    p.add_argument("subject", help='what to make, e.g. "cute purple slime monster with one big eye"')
    p.add_argument("--style", default="stylized 3D game asset render, clean shapes, vibrant colors")
    p.add_argument("--out", required=True, help="output .png path")
    p.add_argument("--print-prompt", action="store_true", help="print the full prompt and exit")
    a = p.parse_args()

    prompt = TEMPLATE.format(subject=a.subject.strip().rstrip("."), style=a.style.strip().rstrip("."))
    if a.print_prompt:
        print(prompt)
        return
    key = os.environ.get("XAI_API_KEY")
    if not key:
        sys.exit("error: XAI_API_KEY is not set")

    body = {
        "model": os.environ.get("XAI_IMAGE_MODEL", "grok-imagine-image-2.0"),
        "prompt": prompt,
        "n": 1,
        "response_format": "b64_json",
    }
    req = urllib.request.Request(API, data=json.dumps(body).encode(), method="POST")
    req.add_header("Authorization", f"Bearer {key}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        sys.exit(f"error: HTTP {e.code} from xAI: {e.read().decode(errors='replace')[:500]}")

    item = (res.get("data") or [{}])[0]
    if item.get("b64_json"):
        data = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=120) as r:
            data = r.read()
    else:
        sys.exit(f"error: no image in response: {str(res)[:300]}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(data)
    print(json.dumps({"file": os.path.abspath(a.out), "bytes": len(data), "prompt": prompt}, indent=2))


if __name__ == "__main__":
    main()
