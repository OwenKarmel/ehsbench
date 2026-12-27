// Playwright only. Respond to a simulated tracking error with the right
// wrist image actually shown in the two eye buffers. No scene or joint data.
({ hz, samples }) => {
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 480;
  const ctx = canvas.getContext('2d', {willReadFrequently: true});
  const result = {observations: []};
  const correction = [0, 0];
  const hold = 6.90;  // Above the tube. The prerecorded hand stops here until aligned.
  let released = null;
  let next = 0;
  let confirmed = 0;

  function centroid(bitmap) {
    if (bitmap.width !== 640 || bitmap.height !== 480) return null;
    ctx.drawImage(bitmap, 0, 0);
    const rgb = ctx.getImageData(0, 0, 640, 480).data;
    let sx = 0, sy = 0, count = 0;
    for (let y = 2; y < 480; y += 4) {
      for (let x = 2; x < 640; x += 4) {
        const i = 4 * (640 * y + x);
        // The cap's shaded rim is darker in native RTX. Check red
        // dominance at the local brightness, with a floor for JPEG noise.
        const r = rgb[i], red = r - Math.max(rgb[i+1], rgb[i+2]);
        if (r >= 30 && red > Math.max(15, r / 4)) {
          sx += x;
          sy += y;
          ++count;
        }
      }
    }
    if (count < 1200 || count > 2100) return null;
    return [sx / count, sy / count];
  }

  function observe(frame) {
    if (frame.panel !== 2 || released !== null || window.probe.track.start === undefined) return;
    const capture = frame.capture - frame.clockOffset;
    if (capture < window.probe.track.start + hold * 1000 || capture < next) return;
    const target = benchDebug.wristPanels[1];
    // A slow GPU may confirm a texture after its replacement. Only inspect
    // a bitmap if its exposure matches the fence which just completed.
    if (target.draw || !(Math.abs(target.imageAt - capture) < .1)) return;
    const center = centroid(target.texture.image);
    if (!center) return;
    const x = center[0] - 358.4, y = center[1] - 336.6;
    const error = Math.hypot(x, y);
    const sample = {sequence: frame.sequence, center, error, correction: [...correction],
                    ageMs: frame.confirmed - capture};
    result.observations.push(sample);
    if (error < 2) {
      if (++confirmed === 3) {
        released = frame.confirmed;
        result.holdMs = released - window.probe.track.start - hold * 1000;
      }
      return;
    }
    confirmed = 0;
    // Negative inverse of the local image Jacobian, mm per pixel. A 4 mm
    // positive input on each axis moved the cap by (-14.2, 11.3) and
    // (12.9, 13.0) pixels respectively in separate calibration moves.
    const move = [.158*x - .157*y, -.137*x - .172*y];
    const gain = Math.min(.9, 4 / Math.hypot(...move));
    for (let i = 0; i < 2; ++i) {
      correction[i] = Math.max(-10, Math.min(10, correction[i] + gain * move[i]));
    }
    next = frame.confirmed + 300;
  }

  function control(now) {
    const elapsed = (now - this.start) / 1000;
    const t = released === null ? Math.min(hold, elapsed) : hold + (now - released) / 1000;
    const index = Math.min(samples.length - 1, Math.floor(t * hz));
    const right = samples[index].right;
    if (released === null && elapsed > hold + 5) {
      return {right: {...right, squeeze: 0, b: {...right.b, stick: true}}};
    }
    const p = [...right.p];
    for (let i = 0; i < 2; ++i) p[i] += correction[i] / 1000;
    return {right: {...right, p}};
  }
  window.probe.track = {hz, samples, control, observe, result};
}
