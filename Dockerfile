# Glucose forecast demo. The forecasting architecture is SSM-CGM-Stream by
# Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386). Research prototype,
# not medical advice. CPU only.
#
#   docker build -t cgm-forecast-demo .
#   docker run --rm -p 127.0.0.1:8000:8000 cgm-forecast-demo
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only torch from the PyTorch CPU wheel index (the default wheel pulls in CUDA libraries).
RUN pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the service needs: the wrapper, the unchanged vendored model code,
# the slim bundle and the licence.
COPY LICENSE ./
COPY vendor/ vendor/
COPY artifacts/bundle.pt artifacts/bundle.pt
COPY demo/ demo/

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]
CMD ["uvicorn", "demo.app:app", "--host", "0.0.0.0", "--port", "8000"]
