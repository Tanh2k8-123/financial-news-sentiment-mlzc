FROM python:3.12-slim

# Install uv binary from official distroless image
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PORT=7860

# Create non-root user (required by Hugging Face Spaces Docker best practices)
RUN useradd -m -u 1000 user && mkdir -p /app && chown user:user /app

USER user
WORKDIR /app

# Install only production runtime dependencies as non-root (no chown layer bloat, no wheel cache)
COPY --chown=user:user pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# Copy serving code and trained model artifacts
COPY --chown=user:user predict.py ./
COPY --chown=user:user models ./models

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn predict:app --host 0.0.0.0 --port ${PORT:-7860}"]
