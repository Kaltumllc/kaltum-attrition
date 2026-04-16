FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train models at build time
RUN python train_models.py

EXPOSE 5000 8000 8501

# Default: Flask
CMD ["python", "app_flask.py"]
