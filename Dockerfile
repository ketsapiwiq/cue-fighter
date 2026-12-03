FROM rocm/pytorch:rocm6.2.2_ubuntu22.04_py3.10_pytorch_release_2.3.0

ENV DEBIAN_FRONTEND=noninteractive
ENV HSA_OVERRIDE_GFX_VERSION=10.3.0

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Keep the image's ROCm torch stack; install matching vision/audio wheels.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/rocm6.2 \
        "torch==2.5.1+rocm6.2" \
        "torchvision==0.20.1+rocm6.2" \
        "torchaudio==2.5.1+rocm6.2"

RUN pip install --no-cache-dir \
        "numpy==1.26.4" \
        "transformers==4.42.3" \
        "librosa==0.10.2.post1" \
        scipy matplotlib pillow timm \
        einops soxr rotary-embedding-torch tqdm

RUN pip install --no-cache-dir --no-deps beat-this

WORKDIR /app
COPY detect_cues.py run_detr.py make_beatthis_sidecars.py resnap_beatthis.py import_cues.py /app/

ENTRYPOINT ["python"]
CMD ["--help"]
