"""Playback must preserve original images and never issue commands."""

from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from tools.realtime import vr_replay


def recording(extra=""):
    archive = ZipFile(BytesIO(), "w")
    records = ["captured_ns,panel,stream,sequence,delivery,path\n"]
    for i in (1, 2, 3, 4):
        for panel in range(1 if i == 1 else 3):
            records.append(f"{i*100000000},{panel},{panel+10},{i},{i},{panel}_{i}.jpg\n")
    archive.writestr("index.csv", "".join(records) + extra)
    return archive


def test_playback_aligns_three_views_and_rejects_repeated_exposures():
    with recording() as archive:
        groups, incomplete = vr_replay.exposures(archive)
        assert incomplete == 1 and list(groups) == [200000000, 300000000, 400000000]
        assert [r["panel"] for r in groups[200000000]] == ["0", "1", "2"]
    with recording("500000000,0,10,2,5,duplicate.jpg\n") as archive:
        with pytest.raises(ValueError, match="repeated"):
            vr_replay.exposures(archive)


def test_new_timing_preserves_the_jpeg_and_checks_each_header_before_sending():
    video = pytest.importorskip("vr_leader_bench.vr.video")
    with recording() as archive:
        group = vr_replay.exposures(archive)[0][200000000]
        payload = b"\xff\xd8\xff\xdbencoded data\xff\xd9"
        for panel, row in enumerate(group):
            tag = video.FrameStamp(panel + 10, 2, 200000000, 201000000, delivery=2)
            archive.writestr(row["path"], video.stamp_jpeg(payload, tag))
        sent = {}
        link = SimpleNamespace(publish_camera=lambda data, p: sent.update({p: data}))
        vr_replay.publish(link, archive, group)
        assert set(sent) == {0, 1, 2}
        assert len({video.read_stamp(frame).captured_ns for frame in sent.values()}) == 1
        for panel, image in sent.items():
            new = video.read_stamp(image)
            assert new.captured_ns > 201000000 and new.captured_ns <= new.ready_ns <= new.forwarded_ns
            assert new.received_ns == 0 and new.stream == panel + 10 and new.delivery == new.sequence == 2
            assert image == video.stamp_jpeg(payload, new)
        sent.clear()
        group[2]["sequence"] = "999"
        with pytest.raises(ValueError, match="metadata"):
            vr_replay.publish(link, archive, group)
        assert not sent


def test_a_late_replay_drops_a_set_and_sends_the_last_exposure_once(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("vr_leader_bench.vr.scene")
    ticks = iter([0, 1, 250000000])
    fake_time = SimpleNamespace(monotonic_ns=lambda: next(ticks), sleep=lambda seconds: None)
    monkeypatch.setattr(vr_replay, "time", fake_time)
    states, sent = [], []
    link = SimpleNamespace(operating=True, scene_id=1, addresses=["http://localhost/"], start=lambda: None,
                           publish_state=lambda _: None, set_scene=lambda _: None,
                           publish_status=lambda value: states.append(value["state"]))
    monkeypatch.setattr(vr_replay, "publish", lambda link, archive, rows: sent.append(rows[0]["sequence"]))
    with recording() as archive:
        vr_replay.run(link, archive)
    assert sent == ["2", "4"]
    assert states[0] == "ready" and states[1] == "running" and states[-1] == "result"
