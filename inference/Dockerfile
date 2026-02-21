FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py onnx_infer.py /app/
COPY models /models

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
