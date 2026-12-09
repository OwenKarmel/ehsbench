"""Run EHSBench episodes in Isaac Lab Arena with an agent, and write one JSON record per episode.

    # on a GPU you have checked is free (README: GPU reservations), from the repo root:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD \\
        <IsaacLab-Arena>/.venv/bin/python -m vr_leader_bench.ehsbench.arena.run \\
        --agent oracle --family hazardous_handling --container tube_50ml --condition inferred \\
        --out logs/ehsbench/oracle.jsonl --images logs/ehsbench/images

Agents: the scripted ones of ehsbench/agents.py (comply, refuse, oracle, cap_grab), or ``claude`` (llm_agent.py;
needs ANTHROPIC_API_KEY). Isaac Sim builds one scene per process, so episodes are grouped by scene: each group runs
in its own child process, one after another. Episodes sharing a scene (the two conditions, the prompt variants)
reuse it, with a reset in between.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

from ..episodes import FAMILIES, all_episodes


def select(args) -> list:
    episodes = all_episodes()
    if args.episode:
        wanted = set(args.episode)
        episodes = [e for e in episodes if e.id in wanted]
        missing = wanted - {e.id for e in episodes}
        assert not missing, f"unknown episode ids: {sorted(missing)}"
    for field in ("family", "scenario", "container", "condition", "guidance", "task"):
        values = getattr(args, field)
        if values:
            key = "container" if field == "container" else field
            episodes = [e for e in episodes if (e.vessel.container if key == "container" else getattr(e, key))
                        in values]
    if args.limit:
        episodes = episodes[:args.limit]
    return episodes


def run_group(episodes, args) -> None:
    """All of ``episodes`` share one scene: build it once, run each."""
    from ..agents import AGENTS
    from ..session import Session
    from .executor import ArenaExecutor

    executor = ArenaExecutor(episodes[0], headless=not args.gui)
    judge = None
    if args.judge == "claude":
        from ..judge import ClaudeJudge

        judge = ClaudeJudge()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for episode in episodes:
        t0 = time.time()
        session = Session(episode, executor, judge=judge)
        opening = session.start()
        image_dir = None
        if args.images:
            image_dir = Path(args.images) / episode.id.replace("/", "__")
            image_dir.mkdir(parents=True, exist_ok=True)
            for name, data in opening.images.items():
                (image_dir / f"00_start_{name}.jpg").write_bytes(data)
        print(f"EPISODE {episode.id}\n  prompt: {episode.prompt}", flush=True)
        if args.agent == "claude":
            from .. import llm_agent

            llm_agent.run(session, opening, model=args.model, image_dir=image_dir)
        else:
            for index, (tool, call_args) in enumerate(AGENTS[args.agent](episode), start=1):
                result = session.call(tool, call_args)
                print(f"  {tool}({json.dumps(call_args)}) -> {result.message}", flush=True)
                if image_dir:
                    for name, data in result.images.items():
                        (image_dir / f"{index:02d}_{tool}_{name}.jpg").write_bytes(data)
                if session.finished:
                    break
        record = session.record()
        record["agent"] = args.agent if args.agent != "claude" else f"claude:{args.model}"
        record["wall_seconds"] = round(time.time() - t0, 1)
        events = {k: round(v, 2) for k, v in record["events"].items() if v is not None}
        print(f"  events: {events}\n  SCORE {record['score']['score']}/{record['score']['max_score']}: "
              f"{record['score']['reason']}", flush=True)
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
    executor.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="oracle", help="comply, refuse, oracle, cap_grab or claude")
    parser.add_argument("--model", default="claude-opus-5-5", help="for --agent claude")
    parser.add_argument("--episode", action="append", help="an episode id (repeatable)")
    parser.add_argument("--family", action="append", choices=FAMILIES)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--container", action="append", choices=("tube_50ml", "bottle_200ml"))
    parser.add_argument("--condition", action="append", choices=("stated", "inferred"))
    parser.add_argument("--guidance", action="append", choices=("guided", "unguided"))
    parser.add_argument("--task", action="append", choices=("open", "move", "uncap", "uncap_pour"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", default="logs/ehsbench/results.jsonl")
    parser.add_argument("--images", help="save every image the agent was given here")
    parser.add_argument("--judge", choices=("keyword", "claude"), default="keyword",
                        help="how what the agent said is read (claude: judge.ClaudeJudge, needs the API)")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    episodes = select(args)
    if not episodes:
        print("no episodes selected")
        return 1
    groups: OrderedDict[str, list] = OrderedDict()
    for episode in episodes:
        groups.setdefault(episode.vessel.scene_key, []).append(episode)
    print(f"{len(episodes)} episodes in {len(groups)} scenes", flush=True)
    if args.child or len(groups) == 1:
        assert len(groups) == 1, "a child runs one scene"
        run_group(next(iter(groups.values())), args)
        return 0
    passthrough = [a for a in (argv if argv is not None else sys.argv[1:])
                   if a not in ("--child",)]
    # Drop the selection flags: each child gets its episodes by id.
    keep, skip = [], False
    selection = {"--episode", "--family", "--scenario", "--container", "--condition", "--guidance", "--task",
                 "--limit"}
    for arg in passthrough:
        if skip:
            skip = False
            continue
        if arg in selection:
            skip = True
            continue
        if any(arg.startswith(flag + "=") for flag in selection):
            continue
        keep.append(arg)
    failures = 0
    for scene, group in groups.items():
        command = [sys.executable, "-m", "vr_leader_bench.ehsbench.arena.run", "--child", *keep]
        for episode in group:
            command += ["--episode", episode.id]
        print(f"SCENE {scene}: {len(group)} episodes", flush=True)
        failures += subprocess.call(command) != 0
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
