FROM python:3.12-slim

WORKDIR /app

# dependencies first, so this layer is cached until requirements.txt changes
# (CPU-only PyTorch keeps the image small; the pinned torch from the default index would pull multi-GB CUDA libraries)
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
