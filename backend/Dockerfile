# DIMEN3D Production Backend Image
# Includes OpenCASCADE / build123d runtime libraries, Tesseract-OCR, LibreDWG (dwg2dxf), and Python API.

FROM python:3.12-slim-bookworm AS libredwg-builder
ARG LIBREDWG_VERSION=0.13.3
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential curl xz-utils ca-certificates pkg-config autoconf automake libtool \
      libpcre2-dev libxml2-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "https://github.com/LibreDWG/libredwg/releases/download/${LIBREDWG_VERSION}/libredwg-${LIBREDWG_VERSION}.tar.xz" -o /tmp/libredwg.tar.xz \
    && mkdir -p /tmp/libredwg \
    && tar -xJf /tmp/libredwg.tar.xz -C /tmp/libredwg --strip-components=1 \
    && cd /tmp/libredwg \
    && ./configure --prefix=/opt/libredwg --disable-bindings --disable-docs \
    && make -j"$(nproc)" \
    && make install \
    && rm -rf /tmp/libredwg /tmp/libredwg.tar.xz

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LD_LIBRARY_PATH="/opt/libredwg/lib" \
    PATH="/opt/libredwg/bin:${PATH}"

# Runtime dependencies for OpenCASCADE/OCP (build123d), OpenCV, PyMuPDF, and Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr \
      tesseract-ocr-eng \
      libgl1 \
      libglib2.0-0 \
      libxrender1 \
      libxext6 \
      libx11-6 \
      libgomp1 \
      libglu1-mesa \
      libfreetype6 \
      libfontconfig1 \
      libpcre2-8-0 \
      libxml2 \
      curl \
    && rm -rf /var/lib/apt/lists/*

# Copy compiled LibreDWG (dwg2dxf) and verify it runs cleanly
COPY --from=libredwg-builder /opt/libredwg /opt/libredwg
RUN ldconfig && which dwg2dxf && tesseract --version | head -n 1

WORKDIR /app/backend
COPY backend/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY backend/app ./app
COPY frontend/dist /app/frontend/dist

RUN mkdir -p /app/backend/data/uploads /app/backend/data/previews /app/backend/data/exports /app/backend/data/temp

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=8s --start-period=25s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/health/capabilities || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
