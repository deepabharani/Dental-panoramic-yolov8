FROM python:3.11-slim

# system libraries that OpenCV needs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# install Python packages first (this layer is cached between rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the app code and the two model files
COPY . .

# Hugging Face expects the app on port 7860
EXPOSE 7860

CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", \
     "--server.enableCORS=false"]
