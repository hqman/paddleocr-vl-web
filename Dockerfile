FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PADDLEOCR_WEB_HOST=0.0.0.0 \
    PADDLEOCR_WEB_PORT=8780 \
    PADDLE_PDX_MODEL_SOURCE=huggingface \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-doc.txt .
RUN pip install --no-cache-dir -r requirements-doc.txt

COPY . .

EXPOSE 8780

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8780"]
