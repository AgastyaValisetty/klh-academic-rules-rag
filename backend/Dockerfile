FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && pip install -r backend/requirements.txt

# Copy backend code, source PDF, cached verified OCR tables, and eval cases (powers /api/benchmark)
COPY backend/ ./backend/
COPY eval/test_cases.json ./eval/test_cases.json
COPY data/extracted/vision_tables.json ./data/extracted/vision_tables.json
COPY ["Problem 1 KLH_Document.pdf", "./Problem 1 KLH_Document.pdf"]

# Build hybrid index (matching container Python/NumPy/scikit-learn) and pre-render 28 PDF page PNGs
# Uses cached vision_tables.json — requires zero API key at build time
RUN python -m backend.ingest

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
