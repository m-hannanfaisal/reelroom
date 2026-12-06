# Hugging Face Space (Docker SDK, CPU). Keys come from the Space secrets as environment variables.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    DOWNLOAD_MODELS=1

WORKDIR /home/user/app
COPY --chown=user pyproject.toml README.md ./
COPY --chown=user app ./app
COPY --chown=user ui ./ui
COPY --chown=user assets ./assets
# Editable, so the code finds assets/ next to app/.
RUN pip install --no-cache-dir -e .

EXPOSE 7860
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
