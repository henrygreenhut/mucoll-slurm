#!/usr/bin/env python3
"""List the existing samples and reconstructions used by the pile-up study.

The hypothesis under test: a model attracted to its finite training pool
places hits of one event on or next to the same training hits once the event
asks for more hits per sensor than the pool holds (lambda = event BX / pool
BX > 1).  Coincident hits then build duplicate track candidates that
duplicate removal collapses, giving fewer tracks.

Two specs are written, both listing only outputs that exist on disk:

- proximity: per occupancy point, the extracted SIM hits and the sampled hits
  of each arm (COUNT models and no-ML replays) for hit_proximity.py;
- tracks: one entry per (point, arm, event) with a digitization output and a
  complete reconstruction, for track_hit_usage.py.

Pool sizes are training-corpus hits in BX units: the 10% and 1% corpora keep
80% of 167 and 17 of 1666 files per polarity; the full model keeps 80% of
the whole 4-BX Norm42 corpus; the full-pool replay draws from all of it.
"""

import argparse
import json
from pathlib import Path


FULL_BX_FILES = 1666
COLLECTIONS = ("VBC", "VEC", "ITBC", "ITEC", "OTBC", "OTEC")
POOL_BX = {
    "count_10pct": 0.8 * 167 / FULL_BX_FILES,
    "replay_10pct": 0.8 * 167 / FULL_BX_FILES,
    "count_1pct": 0.8 * 17 / FULL_BX_FILES,
    "count_full": 0.8 * 4.0,
    "replay_full": 4.0,
    "sim": None,
}
REGIONS = ("theta_000_030", "theta_030_070", "theta_070_110", "theta_110_150", "theta_150_180")
LOW = (("n0010", 10), ("n0017", 17), ("n0036", 36), ("n0129", 129), ("n0464", 464))


def layout(cmp_root):
    """(label, BX, SIM-hit dirs, {arm: sample dirs}, [(point dir, {arm dir: arm})])."""
    study = cmp_root / "norm42_train_10pct"
    ext, memo = study / "occupancy_extension", study / "memorization_check"
    replay, high = study / "replay_control", cmp_root / "norm42_v3_high_occupancy"
    checkpoint = study / "track_checkpoint_10pct" / "n0167"
    by_point = memo / "sim_hits_by_point"
    points = []
    for tag, files in LOW:
        reco = [(ext / "priority2_fast_two_27pct" / tag, {"COUNT": "count_10pct"}),
                (replay / "exact_main" / tag, {"COUNT": "replay_10pct"}),
                (replay / "full_pool" / tag, {"COUNT": "replay_full"}),
                (study / "corpus_1pct" / "eval" / tag, {"COUNT": "count_1pct"}),
                (study / "full_model_low" / tag, {"COUNT": "count_full"})]
        if tag == "n0464":
            reco.append((ext / "priority4_remaining_three_27pct" / tag, {"COUNT": "count_10pct"}))
        points.append((tag, files / FULL_BX_FILES, [by_point / f"priority2_existing_low__{tag}"], {
            "count_10pct": [ext / "priority2_existing_low" / tag / "count_samples"],
            "replay_10pct": [replay / "exact_main" / tag / "count_samples"],
            "replay_full": [replay / "full_pool" / tag / "count_samples"],
            "count_1pct": [study / "corpus_1pct" / "eval" / tag / "count_samples"],
            "count_full": [study / "full_model_low" / tag / "count_samples"],
        }, reco))
    cohorts = ("priority1_10pct_first5", "priority3_10pct_second5")
    points.append(("n0167", 167 / FULL_BX_FILES,
                   [memo / "sim_hits", by_point / "track_checkpoint_10pct__n0167"], {
        "count_10pct": [ext / c / "n0167" / "count_samples" for c in cohorts]
                       + [checkpoint / "count_samples_10pct"],
        "count_full": [checkpoint / "count_samples_full"],
        "replay_10pct": [replay / "exact_main" / f"n0167_{s}" / "count_samples"
                         for s in ("first5", "second5")],
        "replay_full": [replay / "full_pool" / f"n0167_{s}" / "count_samples"
                        for s in ("first5", "second5")],
    }, [(ext / c / "n0167", {"SIM": "sim", "COUNT": "count_10pct"}) for c in cohorts]
       + [(checkpoint, {"SIM": "sim", "COUNT_10PCT": "count_10pct", "COUNT_FULL": "count_full"})]
       + [(replay / m / f"n0167_{s}", {"COUNT": arm})
          for m, arm in (("exact_main", "replay_10pct"), ("full_pool", "replay_full"))
          for s in ("first5", "second5")]))
    one_bx = (ext / "priority3_one_100pct" / "n1666", ext / "priority6_one100_one200" / "n1666")
    points.append(("n1666", 1.0,
                   [by_point / "priority3_one_100pct__n1666", by_point / "priority6_one100_one200__n1666"], {
        "count_10pct": [p / "count_samples" for p in one_bx],
        "replay_10pct": [replay / "exact_full_bx" / "n1666" / "count_samples"],
        "replay_full": [replay / "full_pool" / "n1666" / "count_samples"],
    }, [(p, {"COUNT": "count_10pct"}) for p in one_bx]
       + [(replay / "exact_full_bx" / "n1666", {"COUNT": "replay_10pct"}),
          (replay / "full_pool" / "n1666", {"COUNT": "replay_full"})]))
    points.append(("n3332", 2.0, [by_point / "scan_200pct__n3332"], {
        "count_full": [high / "scan_200pct" / "n3332" / "count_samples"],
        "count_10pct": [ext / "priority6_one100_one200" / "n3332" / "count_samples"],
    }, [(high / "scan_200pct" / "n3332", {"SIM": "sim", "COUNT": "count_full"}),
        (ext / "priority6_one100_one200" / "n3332", {"COUNT": "count_10pct"})]))
    points.append(("n6664", 4.0, [by_point / "scan_400pct__n6664"], {
        "count_full": [high / "scan_400pct" / "n6664" / "count_samples"],
    }, [(high / "scan_400pct" / "n6664", {"SIM": "sim", "COUNT": "count_full"})]))
    return points


def sample_file(directory, event, short):
    return Path(directory) / "test" / event / f"tabddpm_{short}_samples.npy"


def proximity_spec(points):
    rows = []
    for label, bx, sim_dirs, arms, _ in points:
        sim = {path.stem: str(path) for d in sim_dirs if d.is_dir() for path in sorted(d.glob("*.npz"))}
        if not sim:
            continue
        found = {}
        for arm, directories in arms.items():
            events = {}
            for directory in directories:
                for event in sim:
                    if all(sample_file(directory, event, s).is_file() for s in COLLECTIONS):
                        events.setdefault(event, str(directory))
            if events:
                found[arm] = {"pool_bx": POOL_BX[arm], "lambda": bx / POOL_BX[arm],
                              "samples": events}
        rows.append({"label": label, "bx": bx, "sim_hits": sim, "arms": found})
    return {"kind": "hit_pileup_proximity_spec", "points": rows}


def reco_mode(arm_dir):
    if (arm_dir / "unsplit_reco" / "reco_output.edm4hep.root").is_file():
        return "unsplit"
    if all((arm_dir / "theta_reco" / r / "reco_output.edm4hep.root").is_file() for r in REGIONS):
        return "five-region"
    return None


def track_spec(points):
    entries = []
    for label, bx, _, _, sources in points:
        for point_dir, arm_names in sources:
            if not (point_dir / "events").is_dir():
                continue
            for event_dir in sorted((point_dir / "events").iterdir()):
                for dir_name, arm in arm_names.items():
                    arm_dir = event_dir / dir_name
                    digi = point_dir / "digi" / event_dir.name / dir_name / "digi" / "digi_output.edm4hep.root"
                    mode = reco_mode(arm_dir)
                    if mode is None or not digi.is_file():
                        continue
                    entries.append({"point": label, "bx": bx, "arm": arm,
                                    "pool_bx": POOL_BX[arm],
                                    "event_id": event_dir.name, "mode": mode,
                                    "arm_dir": str(arm_dir), "digi": str(digi)})
    return {"kind": "hit_pileup_track_spec", "entries": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmp-root", required=True, type=Path,
                        help="count_tracker_cmp scratch root")
    parser.add_argument("--proximity", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    args = parser.parse_args()
    points = layout(args.cmp_root.resolve())
    proximity = proximity_spec(points)
    tracks = track_spec(points)
    args.proximity.write_text(json.dumps(proximity, indent=2) + "\n")
    args.tracks.write_text(json.dumps(tracks, indent=2) + "\n")
    for row in proximity["points"]:
        arms = ", ".join(f"{a}[{len(v['samples'])}]" for a, v in row["arms"].items())
        print(f"proximity {row['label']}: sim[{len(row['sim_hits'])}] {arms}")
    counts = {}
    for entry in tracks["entries"]:
        counts[(entry["point"], entry["arm"])] = counts.get((entry["point"], entry["arm"]), 0) + 1
    for (point, arm), n in sorted(counts.items()):
        print(f"tracks {point} {arm}: {n} events")
    print(f"track entries: {len(tracks['entries'])}")


if __name__ == "__main__":
    main()
