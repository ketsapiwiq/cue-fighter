FROM rocm/pytorch:rocm7.0.2_ubuntu22.04_py3.10_pytorch_release_2.5.1

ENV DEBIAN_FRONTEND=noninteractive
ENV HSA_OVERRIDE_GFX_VERSION=10.3.0

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        "numpy==1.26.4" \
        "transformers==4.42.3" \
        "librosa==0.10.2.post1" \
        scipy matplotlib pillow timm beat-this

WORKDIR /app
COPY detect_cues.py run_detr.py make_beatthis_sidecars.py resnap_beatthis.py import_cues.py /app/

ENTRYPOINT ["python"]
CMD ["--help"]
