"""Read-only Alex inventory. Graph equality uses the documented SLICES canonicalizer."""
import collections
import csv
import math
import multiprocessing
import tarfile
import time

import numpy as np
from pymatgen.core import Element
from slices.core import SLICES
from slices.utils_wyckoff import get_space_group_num_from_letter_enc

from common24 import HERE, ROOT, digest, read, stream_digest, write

RAW = ROOT / "data/raw/alex_crystalnn_bandgap_nonmetal_shuffled.csv"
ARCHIVES = [ROOT / f"repositories/{repo}/data/alex_crystalnn_bandgap_nonmetal_shuffled.tar.xz"
            for repo in ("SLICES", "MatterGPT")]
STORE = read(ROOT / "experiments/baseline_joint_seed42/vocab.json")["stoi"]
ELEMENTS = {str(element): element.Z for element in Element}
DIRECTIONS = set("+-o")
DECODER = SLICES.__new__(SLICES)


def split_graph(text):
    tokens = text.split()
    first = next(i for i, token in enumerate(tokens) if token in ELEMENTS)
    at = next(i for i in range(first, len(tokens)) if tokens[i].isdigit())
    elements = tokens[first:at]
    if not elements or (len(tokens) - at) % 3:
        raise ValueError("invalid body")
    if first:
        get_space_group_num_from_letter_enc("".join(tokens[:first]))
    edges = []
    for a, b, direction in zip(tokens[at::3], tokens[at + 1::3], tokens[at + 2::3]):
        u, v = int(a), int(b)
        if str(u) != a or str(v) != b or not (0 <= u < len(elements) and 0 <= v < len(elements)):
            raise ValueError("invalid endpoints")
        if len(direction) != 3 or not set(direction) <= DIRECTIONS:
            raise ValueError("invalid translation")
        edges.append((u, v, *(" -o+".index(ch) - 2 for ch in direction)))
    if not edges:
        raise ValueError("empty edges")
    return tuple(ELEMENTS[x] for x in elements), edges, " ".join(tokens[:first])


def canonical(elements, edges):
    def orient(edge):
        u, v, x, y, z = edge
        return (u, v, x, y, z) if u <= v else (v, u, -x, -y, -z)

    dedup = sorted(set(map(orient, edges)))
    ordering = sorted(range(len(elements)), key=elements.__getitem__)
    remap = {original: changed for changed, original in enumerate(ordering)}
    remapped = [orient((remap[u], remap[v], x, y, z)) for u, v, x, y, z in dedup]
    ranked = sorted(remapped, key=lambda row: row[:2])
    weights = [(i+1)**3 for i in range(len(ranked))]
    axes = [tuple(row[k] for row in ranked) for k in (2, 3, 4)]
    permutation = sorted(range(3), key=lambda k: (
        sum(axes[k]), sum(a * b for a, b in zip(weights, axes[k]))))
    groups = [tuple(row[:2]) + tuple(row[k+2] for k in permutation) for row in ranked]
    return tuple(elements[i] for i in ordering), tuple(sorted(groups))


def audit(work):
    i, row = work
    if len(row) != 2 or not math.isfinite(float(row[1])):
        raise ValueError(f"malformed CSV row {i}")
    raw, gap = row
    tokens = raw.split()
    unknown = sorted(set(tokens) - STORE.keys())
    compatible = not unknown and len(tokens) < 415 and not ({">", "<"} & set(tokens))
    try:
        elems, edges, header = split_graph(raw)
    except (StopIteration, ValueError, KeyError):
        return i, raw.strip(), gap, unknown, compatible, None, False, None, None
    canonical_key = canonical(elems, edges)
    coverage = len({vertex for edge in edges for vertex in edge[:2]}) == len(elems)
    if i % 271 == 0:
        DECODER.from_SLICES(raw, strategy=4)
        official = DECODER.get_canonical_SLICES(raw, strategy=4)
        official_elements, official_edges, _ = split_graph(official)
        assert (official_elements, tuple(official_edges)) == canonical_key, i
        native = DECODER.check_SLICES(raw, strategy=4, dupli_check=False)
    else:
        native = None
    return i, raw.strip(), gap, unknown, compatible, canonical_key, coverage, native, header


def split_keys():
    result = {}
    for split in ("train", "val", "test"):
        with (ROOT / f"data/splits/{split}.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        exact = set()
        canon = collections.defaultdict(set)
        for row in rows:
            body = row["SLICES"].strip()
            elems, edges, header = split_graph(body)
            exact.add(body)
            canon[canonical(elems, edges)].add(header)
        result[split] = (exact, canon, len(rows))
    return result


def main():
    started = time.monotonic()
    splits = split_keys()
    counts = collections.Counter()
    unknowns = collections.Counter()
    exact_labels, canonical_counts = {}, {}
    matches = []
    gaps = []
    imports = {str(path.relative_to(ROOT)): digest(path) for path in ARCHIVES}
    archive_rows_sha = {}
    for path in ARCHIVES:
        with tarfile.open(path) as archive:
            members = [member for member in archive.getmembers() if member.name.endswith(".csv")]
            assert len(members) == 1, members
            archive_rows_sha[str(path.relative_to(ROOT))] = stream_digest(archive.extractfile(members[0]))
    with RAW.open() as source, multiprocessing.Pool(processes=8) as pool:
        audited = pool.imap(audit, enumerate(csv.reader(source), 1), chunksize=256)
        for i, text, gap, missing, compatible, ck, coverage, native, header in audited:
            counts["rows"] += 1
            g = float(gap)
            gaps.append(g)
            exact_labels.setdefault(text, set()).add(g)
            unknowns.update(missing)
            counts["vocab_eos_window_fit"] += compatible
            counts["body_has_explicit_eos"] += "<" in text.split()
            counts["parsed"] += ck is not None
            counts["coverage"] += coverage
            counts["c2_terminal_ready_with_appended_eos"] += bool(compatible and coverage)
            if native is not None:
                counts["native_audit_n"] += 1
                counts["native_audit_accepted"] += native
            if ck is None:
                continue
            counts["with_sg_header"] += bool(header)
            canonical_counts[ck, header] = canonical_counts.get((ck, header), 0) + 1
            for split, (exact, canon, _) in splits.items():
                if text in exact:
                    counts[split + "_exact"] += 1
                if ck in canon:
                    counts[split + "_canon_body"] += 1
                    if header in canon[ck]:
                        counts[split + "_canon_with_header"] += 1
                    matches.append((i, split, header in canon[ck], text))
    with (HERE/"data/alex_overlap.csv").open("x") as file:
        writer = csv.writer(file)
        writer.writerow(("alex_line","development_split","same_canonical_header","alex_body"))
        writer.writerows(matches)
    result = dict(counts=dict(counts), raw_bytes=RAW.stat().st_size, raw_sha256=digest(RAW),
        archive_sha256=imports, extracted_csv_sha256=archive_rows_sha,
        split_size={k:s[2] for k,s in splits.items()}, split_sha256={
            k:digest(ROOT/f"data/splits/{k}.csv") for k in splits},
        exact_unique=len(exact_labels), exact_label_conflicts=sum(len(v)>1 for v in exact_labels.values()),
        canonical_distinct=len(canonical_counts),
        absent_vocab_token_row_counts=dict(unknowns.most_common()),
        finite_labels=len(gaps), gap_quantiles=dict(zip(("min","p05","median","p95","max"),
                  np.quantile(gaps,(0,.05,.5,.95,1)).tolist())),
        zeros=gaps.count(0.), elapsed_s=time.monotonic()-started)
    write(HERE/"data/alex_expansion_audit.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    main()
