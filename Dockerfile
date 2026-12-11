FROM python:3.10-slim

# Show logs immediately (otherwise a startup crash can look like an empty log).
ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Download the ML models at build time so the first exam doesn't wait on (or
# fail because of) a runtime download. "|| true": if the build host has no
# internet, the app still downloads them on first use instead of the build failing.
RUN python -c "from face_monitor import _ensure_model_downloaded; _ensure_model_downloaded()" || true
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" || true

# Hosts inject $PORT at runtime (Railway/Render); app.py reads it. HF Spaces uses 7860.
EXPOSE 7860
CMD ["python", "app.py"]
