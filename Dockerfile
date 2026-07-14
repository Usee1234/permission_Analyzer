# =============================================================================
# Permission Analyzer - Docker Image
# Fully self-contained: Python 3.10 + Java 17 + apktool + all ML dependencies
# =============================================================================

FROM python:3.10-slim AS builder

# Install system dependencies needed for building Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (caches this layer)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# =============================================================================
# Runtime stage — smaller final image
# =============================================================================
FROM python:3.10-slim

# Install runtime system dependencies: Java 17 (for apktool) + curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy Python packages from builder stage
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Install apktool
RUN mkdir -p /opt/apktool && \
    curl -fsSL https://github.com/iBotPeaches/Apktool/releases/download/v2.9.3/apktool_2.9.3.jar -o /opt/apktool/apktool.jar && \
    printf '#!/bin/bash\nexec java -jar /opt/apktool/apktool.jar "$@"' > /usr/local/bin/apktool && \
    chmod +x /usr/local/bin/apktool

# Set apktool path environment variable (used by extract_permissions.py)
ENV APKTOOL_PATH=apktool

# Set working directory
WORKDIR /app

# Copy project source code
COPY . .

# Create directories for mounted volumes (ensures they exist even if not mounted)
RUN mkdir -p /app/data /app/db/chroma /app/apks /app/apk_decoded

# Default command: show help
CMD ["python", "run_pipeline.py", "--help"]