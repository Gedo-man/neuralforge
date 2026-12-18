# Multi-stage build for optimized production image
FROM python:3.10-slim as builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Production stage
FROM python:3.10-slim

WORKDIR /app

# Copy Python dependencies from builder
COPY --from=builder /root/.local /root/.local

# Copy application code
COPY neuralforge/ ./neuralforge/
COPY examples/ ./examples/
COPY benchmarks/ ./benchmarks/
COPY NeuralForge_Deep_Dive.py .
COPY README.md .

# Make sure scripts are executable
ENV PATH=/root/.local/bin:$PATH

# Create necessary directories
RUN mkdir -p data_cache logs checkpoints

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import neuralforge; print('healthy')" || exit 1

# Default command - run tests
CMD ["python", "-m", "pytest", "tests/", "-v"]

# Alternative: Run the deep dive demo
# CMD ["python", "NeuralForge_Deep_Dive.py"]
