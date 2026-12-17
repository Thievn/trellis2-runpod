"""TRELLIS.2 image-to-3D handler for RunPod Serverless (Thievn's Lair Studios).

Input (job["input"]):
  image              base64 PNG/JPG/WebP (data URL ok). RGBA with a real alpha skips background removal.
  image_url          alternative to image: an https:// URL to fetch
  resolution         512 | 1024 | 1536                         (default 1024)
  texture_size       512 | 1024 | 2048 | 4096                  (default 1024)
  decimation_target  target triangle count, 1000..500000       (default 20000)
  seed               int                                       (default random, echoed back)
  webp               bool, WebP textures in the GLB             (default false; Roblox wants PNG)
  ss_steps / shape_steps / tex_steps  sampler steps, 1..50     (default from pipeline.json, 12)
  ping               true -> health check only, no generation

Output:
  {glb_base64, glb_bytes, triangles, vertices, seed, resolution, texture_size,
   decimation_target, timings{load_s, generate_s, export_s}, gpu}
  or {"error": "..."}

Env:
  HF_TOKEN           Hugging Face token whose account was approved for
                     facebook/dinov3-vitl16-pretrain-lvd1689m (required)
  TRELLIS2_LOW_VRAM  auto | 0 | 1  (auto = on below 40 GB VRAM)
"""
import base64
import glob
import io
import json
import os
import random
import tempfile
import time
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("ATTN_BACKEND", "flash_attn")

import requests
import runpod
import torch
from huggingface_hub import snapshot_download
from PIL import Image

MODEL_REPO = "microsoft/TRELLIS.2-4B"
DINO_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
REMBG_REPO = "ZhengPeng7/BiRefNet"
RUNPOD_CACHE = "/runpod-volume/huggingface-cache/hub"
WORK_DIR = "/tmp/trellis2_model"
CONFIG_NAME = "pipeline_worker.json"
MAX_RASTER_FACES = 16_777_216          # nvdiffrast limit
MAX_GLB_BYTES = 7 * 1024 * 1024        # base64 must stay under RunPod's ~10 MB job payload limit
PIPELINE_TYPES = {512: "512", 1024: "1024_cascade", 1536: "1536_cascade"}
TEXTURE_SIZES = (512, 1024, 2048, 4096)

_pipe = None
_err = None
_load_s = None


def _runpod_cached_snapshot(repo):
    """Path of a model that RunPod's cached-model feature mounted, if any."""
    pattern = os.path.join(RUNPOD_CACHE, "models--" + repo.replace("/", "--"), "snapshots", "*")
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else None


def _low_vram():
    v = os.environ.get("TRELLIS2_LOW_VRAM", "auto").lower()
    if v in ("1", "true"):
        return True
    if v in ("0", "false"):
        return False
    return torch.cuda.get_device_properties(0).total_memory / 2**30 < 40


def get_pipeline():
    global _pipe, _err, _load_s
    if _pipe is not None:
        return _pipe, None
    _err = None  # a failed load is retried on the next job
    t = time.time()
    try:
        token = os.environ.get("HF_TOKEN") or None
        model_dir = _runpod_cached_snapshot(MODEL_REPO)
        print(f"[trellis2] model source: {'runpod cache' if model_dir else 'huggingface download'}", flush=True)
        if not model_dir:
            model_dir = snapshot_download(MODEL_REPO, token=token)
        try:
            dino_dir = _runpod_cached_snapshot(DINO_REPO) or snapshot_download(DINO_REPO, token=token)
        except Exception as e:
            raise RuntimeError(
                f"Could not download gated {DINO_REPO}. Set HF_TOKEN to a token from an account that was "
                f"approved at https://huggingface.co/{DINO_REPO} ({type(e).__name__}: {e})"
            )

        with open(os.path.join(model_dir, "pipeline.json")) as f:
            cfg = json.load(f)
        cfg["args"]["image_cond_model"]["args"]["model_name"] = dino_dir
        cfg["args"]["rembg_model"]["args"]["model_name"] = REMBG_REPO
        cfg["args"]["low_vram"] = _low_vram()

        # The snapshot dir may be read-only: mirror it with symlinks and add our config beside it.
        os.makedirs(WORK_DIR, exist_ok=True)
        for name in os.listdir(model_dir):
            link = os.path.join(WORK_DIR, name)
            if not os.path.lexists(link):
                os.symlink(os.path.join(model_dir, name), link)
        with open(os.path.join(WORK_DIR, CONFIG_NAME), "w") as f:
            json.dump(cfg, f, indent=1)

        from trellis2.pipelines import Trellis2ImageTo3DPipeline

        pipe = Trellis2ImageTo3DPipeline.from_pretrained(WORK_DIR, CONFIG_NAME)
        pipe.cuda()
        _pipe = pipe
    except Exception as e:
        traceback.print_exc()
        _err = f"{type(e).__name__}: {e}"
    _load_s = round(time.time() - t, 1)
    print(f"[trellis2] pipeline load {_load_s}s error={_err}", flush=True)
    return _pipe, _err


def _load_image(inp):
    if inp.get("image"):
        raw = str(inp["image"]).split(",", 1)[-1]
        data = base64.b64decode(raw)
    elif inp.get("image_url"):
        url = str(inp["image_url"])
        if not url.startswith("https://"):
            raise ValueError("image_url must be https://")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        data = r.content
    else:
        raise ValueError("image (base64) or image_url is required")
    img = Image.open(io.BytesIO(data))
    img.load()
    return img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")


def _int(inp, key, default, lo, hi):
    v = int(inp.get(key, default))
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return v


def handler(job):
    inp = job.get("input") or {}
    if inp.get("ping"):
        return {
            "pong": True,
            "loaded": _pipe is not None,
            "error": _err,
            "load_s": _load_s,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }

    try:
        resolution = int(inp.get("resolution", 1024))
        if resolution not in PIPELINE_TYPES:
            raise ValueError("resolution must be 512, 1024 or 1536")
        texture_size = int(inp.get("texture_size", 1024))
        if texture_size not in TEXTURE_SIZES:
            raise ValueError("texture_size must be 512, 1024, 2048 or 4096")
        decimation_target = _int(inp, "decimation_target", 20000, 1000, 500000)
        seed = inp.get("seed")
        seed = random.randint(0, 2**31 - 1) if seed is None else int(seed)
        webp = bool(inp.get("webp", False))
        steps = {k: _int(inp, k, 12, 1, 50) for k in ("ss_steps", "shape_steps", "tex_steps") if k in inp}
        img = _load_image(inp)
    except Exception as e:
        return {"error": f"bad input: {e}"}

    first = _pipe is None
    pipe, err = get_pipeline()
    if pipe is None:
        return {"error": f"pipeline init failed: {err}"}

    try:
        import o_voxel

        runpod.serverless.progress_update(job, "generating")
        t0 = time.time()
        kwargs = {}
        if "ss_steps" in steps:
            kwargs["sparse_structure_sampler_params"] = {"steps": steps["ss_steps"]}
        if "shape_steps" in steps:
            kwargs["shape_slat_sampler_params"] = {"steps": steps["shape_steps"]}
        if "tex_steps" in steps:
            kwargs["tex_slat_sampler_params"] = {"steps": steps["tex_steps"]}
        mesh = pipe.run(img, seed=seed, pipeline_type=PIPELINE_TYPES[resolution], **kwargs)[0]
        mesh.simplify(MAX_RASTER_FACES)
        t1 = time.time()

        runpod.serverless.progress_update(job, "exporting")
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            verbose=False,
        )
        del mesh
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model.glb")
            if webp:
                glb.export(path, extension_webp=True)
            else:
                glb.export(path)
            with open(path, "rb") as f:
                data = f.read()
        t2 = time.time()

        if len(data) > MAX_GLB_BYTES:
            return {
                "error": f"GLB is {len(data) / 2**20:.1f} MB, over the {MAX_GLB_BYTES / 2**20:.0f} MB payload "
                f"budget. Lower texture_size or decimation_target."
            }
        return {
            "glb_base64": base64.b64encode(data).decode("ascii"),
            "glb_bytes": len(data),
            "triangles": int(len(glb.faces)),
            "vertices": int(len(glb.vertices)),
            "seed": seed,
            "resolution": resolution,
            "texture_size": texture_size,
            "decimation_target": decimation_target,
            "timings": {
                "load_s": _load_s if first else 0,
                "generate_s": round(t1 - t0, 1),
                "export_s": round(t2 - t1, 1),
            },
            "gpu": torch.cuda.get_device_name(0),
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    get_pipeline()  # warm up at worker start so the first job doesn't pay load time twice
    runpod.serverless.start({"handler": handler})
