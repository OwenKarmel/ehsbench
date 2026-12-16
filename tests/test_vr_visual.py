"""Optional CPU-only checks for the camera-guided virtual lift."""

import os
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")


def test_only_the_virtual_hand_receives_the_configured_error():
    pytest.importorskip("vr_leader_bench")
    pytest.importorskip("mujoco")
    import numpy as np
    from tools.realtime.vr_lift import LiftGesture, VisualLift

    base = LiftGesture()
    assert VisualLift().bias_mm == (3., -4.)
    shifted = VisualLift("-6,8")
    for t, fraction in ((3.9, 0), (4.2, .5), (4.5, 1)):
        hand, other = base(t)["right"], shifted(t)["right"]
        delta = np.subtract(other.pop("p"), hand.pop("p"))
        np.testing.assert_allclose(delta * 1000, np.array([-6, 8, 0]) * fraction, atol=1e-9)
        assert hand == other
    for invalid in ("", "0,0", "2,0", "10,1", "-7", "5,3,1", "nan,7", "4,inf"):
        with pytest.raises(ValueError, match="VR_VISUAL_BIAS_MM"):
            VisualLift(invalid)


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
          window.cap = (sequence, time, x, y, panel=2, delay=0, shade=false) => {
            ctx.fillStyle = shade ? 'rgb(150,125,100)' : 'gray';
            ctx.fillRect(0, 0, 640, 480);
            ctx.fillStyle = shade ? 'rgb(64,24,25)' : 'red';
            ctx.beginPath();
            ctx.arc(x, y, 90, 0, Math.PI * 2);
            ctx.fill();
            if (shade) {
              ctx.fillStyle = 'red';
              ctx.beginPath();
              ctx.arc(x, y, 90, Math.PI, Math.PI * 2);
              ctx.fill();
              ctx.fillStyle = 'rgb(27,1,1)';
              ctx.fillRect(0, 0, 200, 480);
            }
            target.imageAt = time + delay;
            probe.track.observe({sequence, panel, capture: time + 9999, clockOffset: 9999, confirmed: time + 30});
          };
        }""")
        track = {"hz": 10, "samples": [{"right": {"p": [.2, -.28, i / 1000], "squeeze": True, "b": {}}}
                                       for i in range(130)]}
        page.evaluate(script, track)
        page.evaluate("""() => {
          probe.track.start = 0;
          cap(10, 6860, 335, 332);                // too early
          cap(11, 6930, 335, 332, 1);             // wrong wrist
          cap(12, 6960, 335, 332, 2, 33);         // different bitmap
          cap(13, 7000, 335, 332);
          cap(14, 7160, 335, 332);                // still moving
          cap(15, 7350, 358, 337);
          cap(16, 7383, 358, 337);
        }""")
        assert page.evaluate("probe.track.result.observations.map(e => e.sequence)") == [13, 15, 16]
        x, y, z = page.evaluate("probe.track.control(7430).right.p")
        assert x < .2 and y > -.28 and z == .069
        page.evaluate("cap(17, 7450, 358, 337)")
        assert page.evaluate("probe.track.result.holdMs") == 580
        assert page.evaluate("probe.track.control(7830).right.p[2]") == .072
        # Shading one side of the cap must not bias the estimate toward
        # the bright half. Ignore both the warm backdrop and dark noise.
        page.evaluate(script, track)
        page.evaluate("probe.track.start = 0; cap(18, 7450, 358, 337, 2, 0, true)")
        sample = page.evaluate("probe.track.result.observations[0]")
        assert sample["error"] < 1
        # With no accepted images, discard the trial instead of proceeding.
        page.evaluate(script, track)
        page.evaluate("probe.track.start = 0")
        failure = page.evaluate("probe.track.control(12250).right")
        assert not failure["squeeze"] and failure["b"]["stick"]
        browser.close()
