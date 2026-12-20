"""Evaluate recorded clips. Semicolons separate required groups, pipes alternatives."""
import argparse
import csv
import logging
import sys
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

if __package__:
    from . import transcriber
else:
    import transcriber

ROOT = Path(__file__).resolve().parent

def matches(text, expected):
    return all(any(option.strip().casefold() in text.casefold()
                   for option in group.split("|") if option.strip())
               for group in expected.split(";") if group.strip())

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=Path, default=ROOT / "tests/scenarios.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "tests/audio")
    parser.add_argument("--results", type=Path, default=ROOT / "results.csv")
    parser.add_argument("--synthetic", action="store_true", help="Add a generated silent smoke-test clip")
    parser.add_argument("--fake", action="store_true", help="Use an empty fake backend for smoke tests only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.fake:
        class Fake:
            def transcribe(self, path):
                return ""
        transcriber._backend = ("fake", Fake())
    with args.scenarios.open(encoding="utf-8-sig", newline="") as f:
        scenarios = list(csv.DictReader(f))
    rows = []
    regions = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="stt-eval-") as tmp:
        if args.synthetic:
            silent = Path(tmp) / "synthetic.wav"
            with wave.open(str(silent), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\0\0" * 16000)
            scenarios.append(dict(clip=str(silent), speaker_region="synthetic",
                                  expected_normalized_contains="", notes="Silence smoke test"))
        for item in scenarios:
            path = args.audio_dir / item["clip"]
            if not path.is_file():
                continue
            result = transcriber.transcribe_audio(str(path))
            expected = item["expected_normalized_contains"]
            passed = result["status"] in ("ok", "empty", "too_short") and matches(result["normalized_text"], expected)
            clip_label = "synthetic.wav" if item["speaker_region"] == "synthetic" else item["clip"]
            row = {"clip": clip_label, "region": item["speaker_region"],
                   "raw_text": result["raw_text"], "normalized_text": result["normalized_text"],
                   "latency_ms": result["latency_ms"], "status": result["status"],
                   "result": "PASS" if passed else "FAIL"}
            rows.append(row)
            regions[row["region"]].append(passed)
            print(" | ".join(str(v) for v in row.values()))
    fields = ["clip", "region", "raw_text", "normalized_text", "latency_ms", "status", "result"]
    with args.results.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Overall {sum(r['result'] == 'PASS' for r in rows)}/{len(rows)}; "
          f"missing clips {len(scenarios) - len(rows)}")
    for region, values in regions.items():
        print(f"{region}: {sum(values)}/{len(values)}")
    if args.fake:
        print("FAKE backend: results do not measure recognition accuracy.")
    print("Keyword checks do not verify accuracy or absence of hallucinations.")

if __name__ == "__main__":
    main()
