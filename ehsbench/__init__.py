"""EHSBench: environmental health and safety judgement for a robot arm at a lab bench (docs/EHSBENCH.md).

catalog (substances, containers, scene states) -> episodes (all the trials, with prompts) -> session (the agent's
tools and the record) -> scoring (the 0/1/2 ladders). arena/ builds and runs them in Isaac Lab Arena with the
reBot B601-RS in the measured room.
"""
