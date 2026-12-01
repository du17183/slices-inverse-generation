"""Decode the exact prefix rows into an auditable state table."""
import csv

from inputs import GRAMMAR, ROOT
from prefix_parser import Parser, Terminator

end = Terminator()
fields = ["row", "horizon", "remaining", "parsed_remaining", "phase", "nodes",
          "edges", "covered", "components", "cycles", "axis_patterns",
          "pending_u", "pending_v", "first_shared_block"]
with (ROOT / "exhaustive/exhaustive_results.csv").open() as source, \
        (ROOT / "exhaustive/prefix_states.csv").open("x", newline="") as output:
    rows = csv.DictReader(source)
    writer = csv.writer(output)
    writer.writerow(fields)
    for row_id, row in enumerate(rows, start=1):
        parser = Parser(GRAMMAR, end, int(row["horizon"]))
        blocked = ""
        for pos, token in enumerate(row["prefix"].split()):
            if token != "<" and token not in parser.content_candidates():
                blocked = pos
                break
            parser.append(token, known_legal=True)
        state = parser.state
        u = state.u if state.phase in ("second", "label") else ""
        v = state.v if state.phase == "label" else ""
        writer.writerow([row_id, row["horizon"], row["remaining"], state.remaining,
                         state.phase, len(state.nodes), len(state.edges),
                         len(state.covered), state.components, state.cycles,
                         state.patterns, u, v, blocked])

