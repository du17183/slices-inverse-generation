"""Instantiate frozen controls or an experiment-specific training wrapper."""
from arch46 import Replica

from study50 import ARMS


def network(arm):
    if arm in ARMS:
        return Replica("M1" if arm in ("M0","M1") else "M3",42)
    if arm in ("T4","T4_clock"):
        from top50 import TOP
        return TOP()
    if arm.startswith(("R4","R5")):
        from mutor50 import MuToR
        return MuToR(arm[:2])
    raise ValueError(arm)
