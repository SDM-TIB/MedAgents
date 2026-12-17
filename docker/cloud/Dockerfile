FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
COPY app/requirements.lock.txt .
RUN pip install --no-cache-dir --no-deps -r requirements.lock.txt && python -m venv /modal && /modal/bin/pip install --no-cache-dir modal==1.7.1
RUN mkdir /search /reviewer /app/data /app/build && chown 1000:1000 /search /reviewer /app/data /app/build
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr-eng tesseract-ocr && rm -rf /var/lib/apt/lists/*
ENV OMP_THREAD_LIMIT=1
COPY app/runtime/ ./
COPY app/web/ web/
COPY app/modal_bridge.py .
COPY cloud/*.py ./
RUN python overlay.py
USER 1000:1000
EXPOSE 8080
CMD ["python","boot.py"]
