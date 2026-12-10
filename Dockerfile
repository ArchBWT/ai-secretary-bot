FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir pillow
COPY nvidia_client.py image_client.py skills.py tg_api.py storage.py process_lock.py healthcheck.py bot.py ./
USER 10001:10001
CMD ["python3", "/app/bot.py"]
