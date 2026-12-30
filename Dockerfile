# Portable container for the Streamlit dashboard.
# Works on Render, Railway, Fly.io, Google Cloud Run and Hugging Face Docker Spaces.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so this layer is cached across code changes.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the rest of the project (src/, app.py, notebooks, data, outputs, ...).
COPY . .

# Hugging Face Docker Spaces expect 7860; Render/Cloud Run inject PORT.
EXPOSE 7860

CMD ["sh", "-c", "streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-7860}"]
