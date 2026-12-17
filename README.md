# trellis2-runpod

Image-to-3D worker for **RunPod Serverless**, built for Thievn's Lair Studios. It wraps
[microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (`microsoft/TRELLIS.2-4B`, MIT) and returns a
textured PBR `.glb` sized for Roblox. It also contains a Claude skill (`claude-skill/`) that makes a Grok
reference image and calls the endpoint.

## How it's built

- `Dockerfile`: CUDA 12.4, PyTorch 2.6, flash-attn 2.7.3, nvdiffrast / CuMesh / FlexGEMM / o-voxel compiled for
  sm_86 (A40, RTX A6000) and sm_89 (L40S). TRELLIS.2 and every extension are pinned to reviewed commits.
- No large weights in the image. `microsoft/TRELLIS.2-4B` comes from RunPod's **cached model** mount
  (`/runpod-volume/huggingface-cache`), falling back to a download. Gated DINOv3 is fetched at startup with `HF_TOKEN`.
  BiRefNet (MIT background removal) and the small TRELLIS-image-large decoder are baked in.
- Background removal uses `ZhengPeng7/BiRefNet` (MIT) instead of TRELLIS.2's default `briaai/RMBG-2.0`, which is
  gated and licensed CC BY-NC 4.0.
- GitHub Actions builds and pushes `ghcr.io/thievn/trellis2-runpod:latest` (and `:<sha>`) on every push to `main`.

## Endpoint settings

| Setting | Value |
|---|---|
| Image | `ghcr.io/thievn/trellis2-runpod:latest` |
| GPU pool | `AMPERE_48` (A40 / RTX A6000, 48 GB) |
| Workers | min 0, max 1 (scale to zero) |
| Idle timeout | 5 s |
| Execution timeout | 600 s |
| Container disk | 40 GB |
| Cached model | `microsoft/TRELLIS.2-4B` |
| Env | `HF_TOKEN` (needs approved access to [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)) |

## API

`POST https://api.runpod.ai/v2/<endpoint_id>/run`

```json
{"input": {"image": "<base64 png>", "resolution": 1024, "texture_size": 2048,
           "decimation_target": 20000, "seed": 42}}
```

| Field | Values | Default |
|---|---|---|
| `image` / `image_url` | base64 or data URL / https URL | required |
| `resolution` | 512, 1024, 1536 | 1024 |
| `texture_size` | 512, 1024, 2048, 4096 | 1024 |
| `decimation_target` | 1000-500000 triangles | 20000 |
| `seed` | int | random |
| `webp` | WebP textures (Roblox needs PNG) | false |
| `ss_steps`, `shape_steps`, `tex_steps` | 1-50 | 12 |
| `ping` | health check only | |

Poll `GET /status/<job_id>`. Output: `glb_base64`, `glb_bytes`, `triangles`, `vertices`, `seed`, `timings`, `gpu`.

## Licenses

TRELLIS.2 code and weights, CuMesh, FlexGEMM, o-voxel and BiRefNet are MIT. DINOv3 is under Meta's DINOv3 License
and is downloaded at runtime, not redistributed. **nvdiffrast** (used by o-voxel to bake textures) is under the NVIDIA
Source Code License, which allows non-commercial use only. Check that before selling generated assets, or switch to a
DRTK-based fork (`TRELLIS_REF` build arg).

## Large models (temporary storage)

GLBs up to 6.5 MB are returned inline as glb_base64. Larger ones are uploaded to the private
Supabase bucket trellis-tmp and returned as glb_url (signed, 15 min) plus delete_url
(the trellis-delete Edge Function, HMAC-signed, 1 h). The client deletes the object right after
downloading, and each upload first removes leftovers older than 1 hour. Needs endpoint env
SUPABASE_URL, SUPABASE_SERVICE_KEY and TRELLIS_DELETE_SECRET (RunPod secrets). Input delivery: auto | url | inline.
