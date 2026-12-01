FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV SHIELDSCAN_DB=/data/shieldscan.db
ENV SHIELDSCAN_REPORT_DIR=/data/reports
RUN mkdir -p /data
EXPOSE 5000
CMD ["gunicorn", "shieldscan.app:create_app()", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "300"]
