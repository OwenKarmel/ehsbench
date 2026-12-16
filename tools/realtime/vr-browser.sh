#!/usr/bin/env bash
# Optional CPU-only setup for --check ... --browser on Ubuntu x86-64.
# Keep Python, Chromium and its runtime libraries out of the Kit environment.
set -euo pipefail
cache="${1:?expected the host cache directory}/vr-browser"
image="${2:?expected an Arena image}"
mkdir -p "$cache"/{lib,python,ms}
# The Arena image lacks these libraries. Include NSS's dynamically loaded
# modules (including libfreeblpriv3), which ldd on Chromium won't list.
dpkg-query -L libnss3 libnspr4 | while read -r file; do
    case "$file" in /usr/lib/x86_64-linux-gnu/*.so|/usr/lib/x86_64-linux-gnu/*.chk) cp -L "$file" "$cache/lib/" ;; esac
done
docker run --rm --user "$(id -u):$(id -g)" --init --shm-size=512m -e HOME=/tmp \
    -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PLAYWRIGHT_BROWSERS_PATH=/browser/ms \
    -v "$cache:/browser" --entrypoint bash "$image" -ec '
        export PYTHONPATH=/browser/python
        export LD_LIBRARY_PATH="/browser/lib:${LD_LIBRARY_PATH:-}"
        unset VK_DRIVER_FILES
        if [[ ! -f /browser/python/playwright-1.51.0.dist-info/METADATA ]]; then
            uv pip install --target /browser/python --link-mode copy playwright==1.51.0
        fi
        if ! compgen -G "/browser/ms/chromium_headless_shell-*/chrome-linux/headless_shell" >/dev/null; then
            python -m playwright install --only-shell chromium
        fi
        python - <<"PY"
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"])
    page = browser.new_page()
    if not page.evaluate("!!document.createElement(\"canvas\").getContext(\"webgl2\")"):
        raise RuntimeError("WebGL2 unavailable")
    print(f"Chromium {browser.version} ready for CPU browser checks")
    browser.close()
PY'
