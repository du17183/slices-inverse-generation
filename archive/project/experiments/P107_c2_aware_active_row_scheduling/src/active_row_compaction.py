from request_state_manager import Status

def active_rows(batch):
    return [r for r in batch if r.status is Status.ACTIVE]

def validate_compaction(before, after):
    assert [r.identity for r in after]==[r.identity for r in before if r.status is Status.ACTIVE]
    assert len({r.identity for r in after})==len(after)

