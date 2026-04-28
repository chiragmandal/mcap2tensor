# syntax=docker/dockerfile:1.6
#
# mcap2tensor: containerised CLI for converting MCAP recordings into shards.
#
# Build:  docker build -t mcap2tensor:latest .
# Run:    docker run --rm -v $PWD:/data mcap2tensor:latest \
#             /data/input.mcap --topics /camera,/lidar,/imu --output /data/shards/

############################
# Stage 1: build wheel
############################
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip build \
 && python -m build --wheel --outdir /dist

############################
# Stage 2: runtime
############################
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Create a non-root user.
RUN groupadd --gid 1000 mcap \
 && useradd  --uid 1000 --gid mcap --shell /bin/bash --create-home mcap

WORKDIR /app
COPY --from=builder /dist/*.whl /tmp/
RUN pip install /tmp/*.whl mcap-ros2-support \
 && rm -rf /tmp/*.whl

USER mcap
WORKDIR /data

ENTRYPOINT ["mcap2tensor"]
CMD ["--help"]
