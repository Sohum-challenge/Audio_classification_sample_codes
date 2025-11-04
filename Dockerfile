# -*- coding: utf-8 -*-

# Base image with Python
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirement file (if they have any additional libs)
COPY requirements.txt /app/

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all submission files (model + inference code)
COPY utils_test.py /app/
COPY model.onnx /app/
COPY classification_inferencing.py /app/

# Default command:
# Organizer will mount /test_input (test data) and /output (results)
# Contract: classification_inferencing.py must read test data from /input and write predictions+metrics to /output
ENTRYPOINT ["python", "classification_inferencing.py", "--data", "/test_input", "--output", "/output"]
