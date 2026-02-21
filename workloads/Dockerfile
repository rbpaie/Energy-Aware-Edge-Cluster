FROM python:3.11-slim
WORKDIR /app
COPY generator.py .
RUN pip install requests
CMD ["python", "generator.py", "--rate", "1.0", "--duration", "900"]
