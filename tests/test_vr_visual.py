"""Optional CPU-only checks for the camera-guided virtual lift."""

import os
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")


def test_virtual_hand_waits_for_three_matching_wrist_exposures():
    script = (Path(__file__).parents[1] / "tools/realtime/vr_visual.js").read_text()
    env = os.environ.copy()
    env.pop("VK_DRIVER_FILES", None)
    with pw.sync_playwright() as engine:
        browser = engine.chromium.launch(args=["--disable-gpu"], env=env)
        page = browser.new_page()
        page.evaluate("""() => {
          window.probe = {};
          const image = document.createElement('canvas');
          image.width = 640;
          image.height = 480;
          const ctx = image.getContext('2d');
          const target = {texture: {image}};
          window.benchDebug = {wristPanels: [null, target]};
          window.cap = (sequence, time, x, y, panel=2, delay=0) => {
            ctx.fillStyle = 'gray';   // Camera JPEGs are opaque.
            ctx.fillRect(0, 0, 640, 480);
            ctx.fillStyle = 'red';
            ctx.beginPath();
            ctx.arc(x, y, 90, 0, Math.PI * 2);
            ctx.fill();
            target.imageAt = time + delay;
            probe.track.observe({sequence, panel, capture: time + 9999, clockOffset: 9999, confirmed: time + 30});
          };
        }""")
        track = {"hz": 10, "samples": [{"right": {"p": [.2, -.28, i / 1000], "squeeze": True, "b": {}}}
                                       for i in range(130)]}
        page.evaluate(script, track)
        page.evaluate("""() => {
          probe.track.start = 0;
          cap(10, 5610, 336, 208);                // too early
          cap(11, 5680, 336, 208, 1);             // wrong wrist
          cap(12, 5710, 336, 208, 2, 33);         // different bitmap
          cap(13, 5750, 336, 208);
          cap(14, 5910, 336, 208);                // still moving
          cap(15, 6100, 361, 213);
          cap(16, 6133, 361, 213);
        }""")
        assert page.evaluate("probe.track.result.observations.map(e => e.sequence)") == [13, 15, 16]
        x, y, z = page.evaluate("probe.track.control(6180).right.p")
        assert x < .2 and y > -.28 and z == .056
        page.evaluate("cap(17, 6200, 361, 213)")
        assert page.evaluate("probe.track.result.holdMs") == 580
        assert page.evaluate("probe.track.control(6580).right.p[2]") == .06
        # With no accepted images, discard the trial instead of proceeding.
        page.evaluate(script, track)
        page.evaluate("probe.track.start = 0")
        failure = page.evaluate("probe.track.control(11000).right")
        assert not failure["squeeze"] and failure["b"]["stick"]
        browser.close()
