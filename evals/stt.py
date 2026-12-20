"""Score consented recordings from a CSV manifest without publishing transcripts."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def run(manifest=None):
    if not manifest:
        print("STT: NOT MEASURED (no recording manifest supplied)")
        return {}
    from stt.transcriber import transcribe_audio
    manifest = Path(manifest)
    groups = defaultdict(lambda: [0] * 6)
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            result = transcribe_audio(str(manifest.parent / row["audio"]))
            ref = " ".join(row["reference"].lower().split())
            hyp = " ".join(result["normalized_text"].lower().split())
            words, chars = ref.split(), list(ref)
            entities = [e.strip().lower() for e in row.get("entities", "").split("|") if e.strip()]
            g = groups[(row.get("region", "unknown"), row.get("condition", "unknown"))]
            g[0] += edit_distance(words, hyp.split())
            g[1] += len(words)
            g[2] += edit_distance(chars, list(hyp))
            g[3] += len(chars)
            g[4] += sum(bool(re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", hyp)) for e in entities)
            g[5] += len(entities)
    for group, (we, wn, ce, cn, eh, en) in groups.items():
        print(f"STT {group}: WER={we/max(1, wn):.3f} CER={ce/max(1, cn):.3f} entity={eh}/{en}")
    return dict(groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", nargs="?")
    run(parser.parse_args().manifest)
