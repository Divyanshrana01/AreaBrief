# The website as one image, for a hosting service. Build it with: docker build -t areabrief .
# It needs DATABASE_URL (a Postgres filled by our load scripts) and OPENAI_API_KEY. REDIS_URL and TAVILY_API_KEY are useful too.
FROM python:3.12-slim

# uv installs exactly the packages that are written in uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1

WORKDIR /app
# The packages come first. They change less often than our code, so the next build can use this step again.
# The mount keeps what uv downloads out of the image.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project
# The page /tested shows the saved test runs, so they belong to the website.
COPY evals ./evals
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked

# From here on it runs as a user who cannot change any of these files.
RUN useradd --no-create-home visitor
USER visitor

# A hosting service can choose another port with PORT.
ENV PATH="/app/.venv/bin:$PATH" PORT=8000
EXPOSE 8000
HEALTHCHECK --start-period=10s CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"]
CMD ["sh", "-c", "exec uvicorn areabrief.api:app --host 0.0.0.0 --port $PORT"]
