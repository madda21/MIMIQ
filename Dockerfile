# MIMIQ. Runs the smoke demo out of the box. The full demo needs ESM-2 650M,
# which is not baked into the image: fetch it with scripts/download_esm2.sh and
# mount it at /esm2, the path MIMIQ_ESM2_DIR points to below.
#
#   docker build -t mimiq .
#   docker run --rm mimiq --list
#   docker run --rm -v "$PWD/esm2_t33_650M_UR50D_08e4846e:/esm2" mimiq score-dq ...
FROM python:3.12.15-slim

LABEL org.opencontainers.image.title="MIMIQ"
LABEL org.opencontainers.image.description="Meta-proteome-scale prediction of HLA-DQ presentation identifies candidates for molecular mimicry"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MIMIQ_ESM2_DIR=/esm2

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/mimiq
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
 && pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

VOLUME ["/esm2"]
ENTRYPOINT ["mimiq"]
CMD ["--list"]
