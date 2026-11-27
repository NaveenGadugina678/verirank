FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY verirank ./verirank
COPY data ./data

EXPOSE 8000
CMD ["uvicorn", "verirank.api:app", "--host", "0.0.0.0", "--port", "8000"]
