#!/usr/bin/env python3
"""Send a reference image to the TRELLIS.2 RunPod Serverless endpoint and save the textured .glb.

Standard library only. Needs two environment variables:
  RUNPOD_API_KEY               RunPod API key (never pass it on the command line)
  RUNPOD_TRELLIS_ENDPOINT_ID   the serverless endpoint id

Examples:
  python generate_3d.py ref.png --preset prop --out assets/models/crate.glb
  python generate_3d.py ref.png --preset hero --seed 7 --out assets/models/boss.glb
  python generate_3d.py --ping
"""
import argparse
import base64
import json
import os
import signal
import struct
import sys
import time
import urllib.error
import urllib.request

API_BASE = os.environ.get("RUNPOD_API_BASE", "https://api.runpod.ai/v2")
MAX_IMAGE_BYTES = 7 * 1024 * 1024  # base64 must stay under RunPod's 10 MB /run payload limit

# Roblox-friendly presets: resolution, texture size, triangle target
PRESETS = {
    "small-prop": {"resolution": 512, "texture_size": 1024, "decimation_target": 5000},
    "prop": {"resolution": 1024, "texture_size": 1024, "decimation_target": 10000},
    "character": {"resolution": 1024, "texture_size": 2048, "decimation_target": 15000},
    "hero": {"resolution": 1024, "texture_size": 2048, "decimation_target": 20000},
    "showcase": {"resolution": 1536, "texture_size": 2048, "decimation_target": 25000},
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def die(msg, code=1):
    log(f"error: {msg}")
    sys.exit(code)


def call(method, url, key, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", "trellis2-claude-skill/1.0")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:500]
        raise RuntimeError(f"HTTP {e.code} from RunPod: {detail}") from None


def glb_stats(data):
    """Check the GLB header and count triangles from its JSON chunk (indexed or not)."""
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("output is not a binary glTF (.glb) file")
    _, _, total = struct.unpack_from("<4sII", data, 0)
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:
        raise ValueError("first GLB chunk is not JSON")
    gltf = json.loads(data[20:20 + chunk_len])
    acc = gltf.get("accessors", [])
    tris = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            if "indices" in prim:
                tris += acc[prim["indices"]]["count"] // 3
            elif "POSITION" in prim.get("attributes", {}):
                tris += acc[prim["attributes"]["POSITION"]]["count"] // 3
    images = gltf.get("images", [])
    mimes = sorted({i.get("mimeType", "?") for i in images})
    return {"triangles": tris, "declared_bytes": total, "textures": len(images), "texture_types": mimes,
            "materials": len(gltf.get("materials", []))}


def download(url):
    """Stream a temporary GLB from its signed URL."""
    req = urllib.request.Request(url, headers={"User-Agent": "trellis2-claude-skill/1.1"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            chunks = []
            while True:
                c = r.read(1 << 20)
                if not c:
                    break
                chunks.append(c)
            return b"".join(chunks)
    except urllib.error.HTTPError as e:
        die(f"download failed: HTTP {e.code} (the link expires after 15 minutes)", 2)


def delete_temp(delete_url):
    """Ask the trellis-delete Edge Function to remove the temp file right away."""
    req = urllib.request.Request(delete_url, data=b"{}", method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", "trellis2-claude-skill/1.1")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode() or "{}")
        if res.get("deleted"):
            log("temp file removed from storage")
            return "deleted"
        log(f"temp cleanup returned: {res}")
        return "cleanup response: " + str(res)[:200]
    except Exception as e:
        log(f"temp cleanup failed ({e}); the storage sweep removes leftovers older than 1 hour")
        return f"cleanup failed: {e}"


def main():
    p = argparse.ArgumentParser(description="Image -> textured GLB via TRELLIS.2 on RunPod Serverless")
    p.add_argument("image", nargs="?", help="reference image (PNG/JPG/WebP); a transparent PNG skips background removal")
    p.add_argument("--out", help="output .glb path (default: assets/models/<image name>.glb)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="hero")
    p.add_argument("--resolution", type=int, choices=[512, 1024, 1536])
    p.add_argument("--texture-size", type=int, choices=[512, 1024, 2048, 4096])
    p.add_argument("--triangles", type=int, help="target triangle count (overrides preset)")
    p.add_argument("--seed", type=int, help="seed for a reproducible result (default random)")
    p.add_argument("--webp", action="store_true", help="WebP textures (smaller; Roblox needs PNG, so off by default)")
    p.add_argument("--timeout", type=int, default=900, help="total seconds to wait, including a cold start (default 900)")
    p.add_argument("--poll", type=float, default=4.0, help="seconds between status checks (default 4)")
    p.add_argument("--endpoint-id", help="override RUNPOD_TRELLIS_ENDPOINT_ID")
    p.add_argument("--ping", action="store_true", help="health check only: wakes a worker and reports load state")
    p.add_argument("--delivery", choices=["auto", "inline", "url"], default="auto",
                   help="auto: inline up to 6.5 MB, otherwise a temporary download link that is deleted after download")
    p.add_argument("--dry-run", action="store_true", help="validate inputs and print the request without sending it")
    a = p.parse_args()

    key = os.environ.get("RUNPOD_API_KEY", "")
    endpoint = a.endpoint_id or os.environ.get("RUNPOD_TRELLIS_ENDPOINT_ID", "")

    if a.ping:
        job_input = {"ping": True}
    else:
        if not a.image:
            p.error("an image path is required (or use --ping)")
        if not os.path.isfile(a.image):
            die(f"image not found: {a.image}")
        raw = open(a.image, "rb").read()
        if len(raw) > MAX_IMAGE_BYTES:
            die(f"image is {len(raw) / 2**20:.1f} MB; resize it under 7 MB (1024-2048 px is plenty)")
        settings = dict(PRESETS[a.preset])
        if a.resolution:
            settings["resolution"] = a.resolution
        if a.texture_size:
            settings["texture_size"] = a.texture_size
        if a.triangles:
            settings["decimation_target"] = a.triangles
        job_input = {"image": base64.b64encode(raw).decode("ascii"), **settings, "webp": a.webp}
        if a.delivery != "auto":
            job_input["delivery"] = a.delivery
        if a.seed is not None:
            job_input["seed"] = a.seed

    out = a.out
    if not a.ping and not out:
        out = os.path.join("assets", "models", os.path.splitext(os.path.basename(a.image))[0] + ".glb")

    if a.dry_run:
        shown = {k: (f"<{len(v)} base64 chars>" if k == "image" else v) for k, v in job_input.items()}
        print(json.dumps({"endpoint": endpoint or "<RUNPOD_TRELLIS_ENDPOINT_ID unset>", "input": shown, "out": out}, indent=2))
        return

    if not key:
        die("RUNPOD_API_KEY is not set")
    if not endpoint:
        die("RUNPOD_TRELLIS_ENDPOINT_ID is not set (or pass --endpoint-id)")

    base = f"{API_BASE}/{endpoint}"
    job = call("POST", f"{base}/run", key, {"input": job_input})
    job_id = job.get("id")
    if not job_id:
        die(f"RunPod did not return a job id: {job}")
    log(f"submitted job {job_id}")

    def cancel(*_):
        try:
            call("POST", f"{base}/cancel/{job_id}", key, {})
            log(f"cancelled job {job_id}")
        except Exception as e:
            log(f"cancel failed: {e}")
        sys.exit(130)

    signal.signal(signal.SIGINT, cancel)
    start = time.time()
    last = None
    st = {}
    while True:
        elapsed = time.time() - start
        if elapsed > a.timeout:
            log(f"timed out after {int(elapsed)}s; cancelling so the worker stops billing")
            cancel()
        try:
            st = call("GET", f"{base}/status/{job_id}", key, timeout=60)
        except Exception as e:
            log(f"status check failed ({e}); retrying")
            time.sleep(a.poll)
            continue
        status = st.get("status")
        if status != last:
            hint = " (waiting for a worker; a cold start can take a few minutes)" if status == "IN_QUEUE" else ""
            log(f"[{int(elapsed)}s] {status}{hint}")
            last = status
        if status in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            break
        time.sleep(a.poll)

    output = st.get("output") or {}
    if status != "COMPLETED":
        die(f"job {status}: {st.get('error') or output.get('error') or 'no details'}", 2)
    if isinstance(output, dict) and output.get("error"):
        die(f"worker error: {output['error']}", 2)

    if a.ping:
        print(json.dumps({"job_id": job_id, **output, "seconds": round(time.time() - start, 1)}, indent=2))
        return

    cleanup = None
    if output.get("glb_url"):
        data = download(output["glb_url"])
        cleanup = "pending"
    elif output.get("glb_base64"):
        data = base64.b64decode(output["glb_base64"])
    else:
        die("worker returned neither glb_base64 nor glb_url", 2)
    try:
        if not data:
            raise ValueError("downloaded file is empty")
        stats = glb_stats(data)
    finally:
        if cleanup == "pending" and output.get("delete_url"):
            cleanup = delete_temp(output["delete_url"])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        f.write(data)

    meta = {k: v for k, v in output.items() if k != "glb_base64"}
    report = {
        "file": os.path.abspath(out),
        "size_mb": round(len(data) / 2**20, 2),
        "triangles": stats["triangles"],
        "textures": stats["textures"],
        "texture_types": stats["texture_types"],
        "seed": meta.get("seed"),
        "resolution": meta.get("resolution"),
        "texture_size": meta.get("texture_size"),
        "worker_timings": meta.get("timings"),
        "gpu": meta.get("gpu"),
        "queue_seconds": round((st.get("delayTime") or 0) / 1000, 1),
        "execution_seconds": round((st.get("executionTime") or 0) / 1000, 1),
        "wall_seconds": round(time.time() - start, 1),
        "job_id": job_id,
        "delivery": "supabase" if output.get("glb_url") else "inline",
        "temp_cleanup": cleanup if cleanup is not None else "not needed (inline)",
    }
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        die(str(e))
