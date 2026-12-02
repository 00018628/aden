# Full containerisation of the Streamlit app, built from the exact versions in uv.lock.
#   docker build -t mlda-cw1 .
#   docker run -p 8501:8501 mlda-cw1      -> open http://localhost:8501
FROM python:3.12-slim

# uv pinned to a fixed release (the version used to create uv.lock) so the build is repeatable
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# Install dependencies first (cached layer), exactly as pinned in uv.lock
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Project files
COPY src ./src
COPY app ./app
COPY data ./data
COPY models ./models

EXPOSE 8501
CMD ["uv", "run", "--frozen", "streamlit", "run", "app/Home.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
