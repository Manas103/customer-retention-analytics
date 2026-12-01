# Runs the unit tests and the full smoke pipeline on the committed real-data sample.
# The full dataset run is scripts/reproduce.sh (it downloads the data; not baked into the image).
#   docker build -t customer-retention-analytics .
#   docker run --rm customer-retention-analytics
#   docker run --rm -p 8501:8501 customer-retention-analytics dashboard   # sample-data dashboard
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER 10001
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["bash", "scripts/docker_entry.sh"]
