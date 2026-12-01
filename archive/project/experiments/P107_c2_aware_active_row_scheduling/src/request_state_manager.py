from dataclasses import dataclass, field
from enum import Enum
import hashlib
from mask30 import Prefix, lower_bound

WINDOW = 415

class Status(str, Enum):
    QUEUED = "QUEUED"
    ACTIVE = "ACTIVE"
    EOS = "EOS_FINISHED"
    C2 = "C2_TERMINATED"
    LIMIT = "TOKEN_LIMIT"
    TIMEOUT = "TIMEOUT"
    ERROR = "RUNTIME_ERROR"
    NUMERIC = "NUMERIC_FAILED"
    CANCELLED = "CANCELLED"

@dataclass
class Request:
    spec: dict
    prefix: Prefix
    status: Status = Status.QUEUED
    slot: int | None = None
    generated: list[int] = field(default_factory=list)
    first_service: float | None = None
    first_token: float | None = None
    prefill_s: float | None = None
    ended: float | None = None
    last_iteration: int = -1
    entered_iteration: int = -1
    diagnostic: str | None = None

    @property
    def identity(self):
        return self.spec["request_id"]

    @property
    def position(self):
        return len(self.generated)

    def enter(self, slot, iteration, now):
        if self.status is not Status.QUEUED:
            raise ValueError("Only queued requests may enter")
        self.status, self.slot = Status.ACTIVE, slot
        self.entered_iteration, self.first_service = iteration, now

    def finish(self, status, now, reason=None):
        if self.status not in {Status.ACTIVE,Status.QUEUED} or status in {Status.ACTIVE,Status.QUEUED}:
            raise ValueError("Illegal request transition")
        self.status,self.ended,self.diagnostic=status,now,reason

    def closure(self):
        s=self.prefix
        missing=s.n-s.coverage_bits.bit_count()
        pending=0
        bits=0
        if s.phase=="second": pending,bits=2,1<<s.u
        if s.phase=="image": pending,bits=1,(1<<s.u)|(1<<s.v)
        if s.phase=="header":
            pending=s.g.header_distance.get(s.header,0)+1
            missing=max(1,missing)
        needed=1+pending+lower_bound(missing-(bits&~s.coverage_bits).bit_count())
        eos_ready=s.phase=="edge" and missing==0
        return needed, eos_ready, s.phase

def stream(spec, horizon=WINDOW):
    import numpy as np
    k=hashlib.sha256(spec["request_id"].encode()).digest()
    seq=np.random.SeedSequence([int(spec["rng"]),int.from_bytes(k[:8],"big"),
                                int.from_bytes(k[8:16],"big")])
    return np.random.Generator(np.random.PCG64DXSM(seq)).random(horizon)

class SlotRegistry:
    def __init__(self, count):
        self.owners=[None]*count

    def acquire(self, job):
        if job.identity in self.owners:
            raise ValueError("Request already owns a slot")
        slot=self.owners.index(None)
        self.owners[slot]=job.identity
        return slot

    def release(self, request):
        slot=request.slot
        if slot is None or self.owners[slot]!=request.identity:
            raise ValueError("Slot/request identity mismatch at release")
        self.owners[slot]=None
        request.slot=None

    def verify(self, requests):
        if len({job.slot for job in requests})!=len(requests):
            raise ValueError("Duplicate active slot")
        if any(job.slot is None or self.owners[job.slot]!=job.identity for job in requests):
            raise ValueError("Active cache identity mismatch")

