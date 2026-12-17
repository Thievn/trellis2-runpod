---
name: trellis-3d
description: Turn an idea into a textured, Roblox-ready .glb 3D model. Generates one detailed 3/4-view reference image with Grok, sends it to Thievn's Lair Studios' TRELLIS.2 endpoint on RunPod Serverless, and saves the model into the project's assets folder. Use when asked to make, generate or model a 3D prop, creature, monster, character, weapon or building from a description or an image.
---

# TRELLIS.2 image-to-3D (Thievn's Lair Studios)

Two steps: make one clean reference image, then turn it into a textured `.glb`.
Scripts live next to this file and use only the Python standard library.

## Setup (once)

Environment variables, never written into files or printed:

- `XAI_API_KEY`: Grok Imagine for reference images
- `RUNPOD_API_KEY`: RunPod API key
- `RUNPOD_TRELLIS_ENDPOINT_ID`: the TRELLIS.2 serverless endpoint id

Check the endpoint with `python generate_3d.py --ping`. The first call after a quiet spell
wakes a worker (cold start), which can take a few minutes.

## Step 1: reference image

TRELLIS.2 reconstructs the whole object from ONE picture, so the picture decides the model.
The image must be:

- one object or creature only, whole silhouette in frame with margin, nothing cropped
- a **3/4 view** from slightly above, so the front, one side and the top all show
- on a plain, solid, light neutral background with soft even studio light
- free of ground shadows, floors, scenery, text, logos and extra props
- **never** a turnaround sheet, a front/side/back layout, a collage or several views

Generate it:

```bash
python make_reference.py "<subject with materials, colors and key details>" \
  --style "stylized Roblox game asset, chunky readable shapes" \
  --out refs/<name>.png
```

Write the subject like a prop brief: what it is, what it's made of, colors, and the two or
three details that sell it ("cracked obsidian golem with glowing orange veins, mossy shoulders,
one broken horn"). Characters stand in a relaxed A-pose with arms away from the body, so
the limbs come out as separate shapes. Look at the image before spending GPU time. If a
view is cut off, there's more than one object, or there's a turnaround layout, make it again.

If the user already has an image, use it. A transparent PNG skips the worker's background removal.

## Step 2: generate the 3D model

```bash
python generate_3d.py refs/<name>.png --preset <preset> --out assets/models/<name>.glb
```

| Preset | Use for | Resolution | Texture | Triangles |
|---|---|---|---|---|
| `small-prop` | coins, pickups, small clutter | 512 | 1024 | 5,000 |
| `prop` | crates, furniture, weapons, doors | 1024 | 1024 | 10,000 |
| `character` | NPCs, pets, mid-size monsters | 1024 | 2048 | 15,000 |
| `hero` (default) | bosses, hero monsters, centerpiece props | 1024 | 2048 | 20,000 |
| `showcase` | close-up hero pieces, thumbnails | 1536 | 2048 | 25,000 |

Override with `--triangles N`, `--texture-size 512|1024|2048|4096`, `--resolution 512|1024|1536`,
and `--seed N` to reproduce or vary a result. Roblox caps a single MeshPart at 20,000
triangles on import, so keep `--triangles` at 20,000 or under unless the model is going to be
split. Textures default to PNG, because Roblox doesn't read WebP inside GLB files.

The script submits to `/run`, polls `/status/{id}` every few seconds (default timeout 900 s,
enough for a cold start), cancels the job on timeout or Ctrl+C so nothing keeps billing,
checks the GLB header, then writes `<name>.glb` plus `<name>.json` with the stats.

**Large models:** GLBs up to 6.5 MB come back inline. Bigger ones (common with 2048 textures)
are put in temporary private storage, and the worker returns a download link plus a signed
delete link. The script downloads the file, checks it, and immediately deletes the temporary
copy, so storage stays empty. If cleanup fails, leftovers older than 1 hour are removed on the
next large job. The JSON report shows `delivery` (inline or supabase) and `temp_cleanup`.
Use `--delivery url` to always use the download link, or `--delivery inline` to force base64.
Nothing about storage needs a key on this machine.

## Report back

Tell the user the file path, size in MB, triangle count, texture size, seed, and how long it took,
all read from the printed JSON. On failure, quote the error line and use the fixes below.

| Error | Fix |
|---|---|
| `RUNPOD_API_KEY / ENDPOINT_ID is not set` | ask the user to set the env var; never ask them to paste it in chat |
| `pipeline init failed ... dinov3` | the endpoint's HF_TOKEN lacks DINOv3 access: approve it at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m |
| `too big to return inline` / `storage delivery failed` | temporary storage is not configured or failed on the endpoint; report it, or retry with a lower `--texture-size` |
| `download failed: HTTP 400` | the 15-minute download link expired; run the job again |
| `timed out` | no worker was free or it was a slow cold start. Run again; try `--ping` first |
| `HTTP 401` | wrong or revoked RunPod key |
| odd or broken geometry | fix the reference image (single object, full 3/4 view, plain background), then try 2-3 seeds |

## Cost

The endpoint runs on 48 GB A40/A6000 serverless workers at about $1.22/hour, billed per second,
and scales to zero when idle. A warm generation is about 30-90 s, roughly $0.01-0.03. A cold start
adds model loading. Each Grok reference image costs about $0.04. Don't batch dozens of jobs
without the user's go-ahead.

## Roblox import

In Roblox Studio use **3D Importer** (Avatar/Home -> Import 3D), pick the `.glb`, and keep
"Import textures" on. Models come out about 1 stud across, so scale them up in the importer
or with the Scale tool.
