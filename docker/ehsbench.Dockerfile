# EHSBench on Isaac Lab Arena: Arena's image with ehsbench installed as an Arena plugin (the isaaclab_arena.plugins
# entry point in pyproject.toml), as Arena's "Arena in your repository" guide installs a package. Arena reads plugins
# from the installed package's metadata, so rebuild this image when the entry points change.
#
#   docker build -f docker/ehsbench.Dockerfile --build-arg ARENA_IMAGE=isaaclab_arena:main-c0538a1 \
#       -t ehsbench-arena:latest .
#
# ARENA_IMAGE: Arena's image, built with Arena's docker/build_docker.sh at a commit with plugin support (upstream
# PR #1804, merged 2026-12-03). tools/arena.sh runs commands in the result with this checkout mounted over
# /work/ehsbench, so code changes need no rebuild.
ARG ARENA_IMAGE=isaaclab_arena:main-c0538a1
FROM ${ARENA_IMAGE}

ARG ARENA_DIR=/workspaces/isaaclab_arena
COPY pyproject.toml README.md /work/ehsbench/
COPY ehsbench /work/ehsbench/ehsbench
COPY assets /work/ehsbench/assets
# Arena's docker/external_project/install_package.sh: install with Arena's uv settings (its overrides, constraints and
# excluded packages).
RUN uv pip install --project "${ARENA_DIR}" --editable /work/ehsbench && \
    chmod -R a+rwX /work/ehsbench
ENV EHSBENCH_CACHE=/work/cache
