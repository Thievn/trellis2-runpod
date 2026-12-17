# TRELLIS.2 image-to-3D worker for RunPod Serverless (Thievn's Lair Studios)
# Built for 48 GB Ampere cards (A40 / RTX A6000 = sm_86), with sm_89 (L40S) as a fallback.
# Model weights are NOT baked in: microsoft/TRELLIS.2-4B comes from RunPod's cached-model
# mount (or a one-time download), and gated DINOv3 is fetched at startup with HF_TOKEN.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    OPENCV_IO_ENABLE_OPENEXR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="8.6;8.9" \
    MAX_JOBS=4 \
    ATTN_BACKEND=flash_attn \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/models/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.10 python3.10-dev python3-pip git ninja-build g++ \
      libgl1 libglib2.0-0 libjpeg-dev libwebp-dev \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# PyTorch 2.6 + CUDA 12.4 (what TRELLIS.2 is tested with) and a prebuilt flash-attn wheel
RUN pip install --no-cache-dir --upgrade pip setuptools wheel ninja && \
    pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 \
      --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir \
      https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

# CUDA extensions, pinned to reviewed commits
ARG NVDIFFRAST_REF=253ac4fcea7de5f396371124af597e6cc957bfae
ARG CUMESH_REF=12289e1062f0603f2f0d0771b02e1395d247f26f
ARG FLEXGEMM_REF=6dd94a859c26ee8246888502eada3dd8ad85532e
RUN git clone https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast && \
    cd /tmp/nvdiffrast && git checkout $NVDIFFRAST_REF && \
    pip install --no-cache-dir --no-build-isolation /tmp/nvdiffrast && rm -rf /tmp/nvdiffrast
RUN git clone --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/CuMesh && \
    cd /tmp/CuMesh && git checkout $CUMESH_REF && git submodule update --init --recursive && \
    pip install --no-cache-dir --no-build-isolation /tmp/CuMesh && rm -rf /tmp/CuMesh
RUN git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/FlexGEMM && \
    cd /tmp/FlexGEMM && git checkout $FLEXGEMM_REF && git submodule update --init --recursive && \
    pip install --no-cache-dir --no-build-isolation /tmp/FlexGEMM && rm -rf /tmp/FlexGEMM

# Official microsoft/TRELLIS.2, pinned
ARG TRELLIS_REF=75fbf0183001ed9876c8dbb35de6b68552ee08bd
RUN git clone https://github.com/microsoft/TRELLIS.2.git /app/TRELLIS.2 && \
    cd /app/TRELLIS.2 && git checkout $TRELLIS_REF && git submodule update --init --recursive && \
    pip install --no-cache-dir --no-build-isolation --no-deps /app/TRELLIS.2/o-voxel
ENV PYTHONPATH=/app/TRELLIS.2

# Bake the small, ungated, MIT-licensed helpers so cold starts only fetch DINOv3:
#  - ZhengPeng7/BiRefNet: background removal (replaces briaai/RMBG-2.0, which is gated + non-commercial)
#  - microsoft/TRELLIS-image-large sparse-structure decoder referenced by TRELLIS.2's pipeline.json
RUN python -c "from huggingface_hub import snapshot_download as s; \
s('ZhengPeng7/BiRefNet'); \
s('microsoft/TRELLIS-image-large', allow_patterns=['ckpts/ss_dec_conv3d_16l8_fp16*'])"

# No GPU on the build runner, so check the packages are installed without importing triton kernels
RUN python -c "import importlib.util as u; m=['o_voxel','cumesh','flex_gemm','nvdiffrast','flash_attn','utils3d','trellis2']; miss=[x for x in m if u.find_spec(x) is None]; assert not miss, miss; print('extensions ok')"

COPY handler.py /app/handler.py
WORKDIR /app
CMD ["python", "-u", "/app/handler.py"]
