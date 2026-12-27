FROM python:3.12-slim

WORKDIR /app

# Install dependencies. The training packages are in requirements-train.txt, and the OpenClaw and
# Codex programs are left out: without a sign-in in the container they can only fail, slowly.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source, default policies and the license
COPY LICENSE ./
COPY src/ ./src/
COPY policies/ ./policies/

# Runtime volumes — mounted by docker-compose:
#   /app/catalog  → model catalog (raw + normalized)
#   /app/state    → runtime provider health
#   /app/data     → SQLite routing history
VOLUME ["/app/catalog", "/app/state", "/app/data"]

EXPOSE 7771
ENV NEXUS_ROUTER_HOST=0.0.0.0

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7771/health', timeout=3)" || exit 1

CMD ["python", "-m", "src.server", "--port", "7771"]
