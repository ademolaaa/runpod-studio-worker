# RunPod Serverless GPU Worker: MuseTalk 1.5 Native 1080p Lip-Sync on RTX 4090
# Build directly via RunPod GitHub integration (no local GPU/Docker required).
FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MUSETALK_DIR=/workspace/MuseTalk \
    FFMPEG_PATH=/usr/bin

# 1. System libraries + FFmpeg + build utilities for xtcocotools / mmcv helpers
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    wget \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 2. Clone official MuseTalk 1.5 repository
RUN git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git /workspace/MuseTalk

WORKDIR /workspace/MuseTalk

# 3. Install core MuseTalk inference packages + pin numpy==1.23.5 first
RUN pip install --no-cache-dir \
    numpy==1.23.5 \
    cython==0.29.37 \
    diffusers==0.30.2 \
    accelerate==0.28.0 \
    opencv-python-headless==4.9.0.80 \
    soundfile==0.12.1 \
    transformers==4.39.2 \
    huggingface_hub==0.30.2 \
    librosa==0.11.0 \
    einops==0.8.1 \
    imageio[ffmpeg] \
    ffmpeg-python \
    omegaconf \
    requests

# 4. Install MMLab stack with prebuilt CUDA 11.8 / PyTorch 2.1 wheels (zero compilation)
RUN pip install --no-cache-dir -U openmim && \
    mim install mmengine && \
    pip install --no-cache-dir mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html && \
    mim install "mmdet==3.2.0" && \
    mim install "mmpose==1.2.0" && \
    pip install --no-cache-dir numpy==1.23.5

# 5. Install RunPod Serverless SDK and worker helpers
COPY requirements.txt /workspace/MuseTalk/worker_requirements.txt
RUN pip install --no-cache-dir -r /workspace/MuseTalk/worker_requirements.txt

# 6. Pre-bake all MuseTalk 1.5 weights into the Docker image directly from HF/PyTorch/GDrive
RUN mkdir -p \
    models/musetalkV15 \
    models/dwpose \
    models/face-parse-bisent \
    models/sd-vae \
    models/whisper \
    /root/.cache/torch/hub/checkpoints

RUN python3 -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download('TMElyralab/MuseTalk', 'musetalkV15/musetalk.json', local_dir='models', local_dir_use_symlinks=False); \
    hf_hub_download('TMElyralab/MuseTalk', 'musetalkV15/unet.pth', local_dir='models', local_dir_use_symlinks=False); \
    hf_hub_download('stabilityai/sd-vae-ft-mse', 'config.json', local_dir='models/sd-vae', local_dir_use_symlinks=False); \
    hf_hub_download('stabilityai/sd-vae-ft-mse', 'diffusion_pytorch_model.bin', local_dir='models/sd-vae', local_dir_use_symlinks=False); \
    hf_hub_download('openai/whisper-tiny', 'config.json', local_dir='models/whisper', local_dir_use_symlinks=False); \
    hf_hub_download('openai/whisper-tiny', 'pytorch_model.bin', local_dir='models/whisper', local_dir_use_symlinks=False); \
    hf_hub_download('openai/whisper-tiny', 'preprocessor_config.json', local_dir='models/whisper', local_dir_use_symlinks=False); \
    hf_hub_download('yzd-v/DWPose', 'dw-ll_ucoco_384.pth', local_dir='models/dwpose', local_dir_use_symlinks=False)"

RUN curl -fsSL https://huggingface.co/ManyOtherFunctions/face-parse-bisent/resolve/main/79999_iter.pth -o models/face-parse-bisent/79999_iter.pth && \
    curl -fsSL https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth

# 7. Pre-cache S3FD face detector weights and verify critical imports at build time
RUN curl -fsSL https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth \
    -o /root/.cache/torch/hub/checkpoints/s3fd-619a316812.pth && \
    python3 -c "import torch, diffusers, transformers, mmdet, mmpose, mmcv, runpod; \
    from musetalk.models.vae import VAE; \
    from musetalk.models.unet import UNet, PositionalEncoding; \
    from musetalk.utils.face_parsing import FaceParsing; \
    print('MuseTalk 1.5 image verification OK')"

# 8. Copy serverless handler
COPY handler.py /workspace/MuseTalk/handler.py

CMD ["python3", "-u", "/workspace/MuseTalk/handler.py"]
