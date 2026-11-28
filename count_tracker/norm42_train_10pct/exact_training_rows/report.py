#!/usr/bin/env python3
"""Report digitization survival and five-region tracks for exact training rows."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from count_tracker_checkpoint_report import COLLECTIONS, collection_size  # noqa: E402


EVENTS = ("train_only", "train_plus_val")
REGIONS = ("theta_000_030", "theta_030_070", "theta_070_110", "theta_110_150", "theta_150_180")
REFERENCES = {
    "train_only": {"label": "7.743% random SIM (nearest existing point)", "mean": 13548.8, "std": 824.1454361943648},
    "train_plus_val": {"label": "10.024% random SIM", "mean": 19699.4, "std": 1268.6156234257878},
}


def read_event(root, event):
    import uproot
    digi_path = root / "digi" / event / "digi" / "digi_output.edm4hep.root"
    with uproot.open(digi_path) as file:
        tree = file["events"]
        entering = sum(collection_size(tree, sim) for sim, _ in COLLECTIONS.values())
        digitized = sum(collection_size(tree, digi) for _, digi in COLLECTIONS.values())
    regional = {}
    for region in REGIONS:
        path = root / "events" / event / "theta_reco" / region / "reco_output.edm4hep.root"
        with uproot.open(path) as file:
            regional[region] = collection_size(file["events"], "SiTracks_objIdx", "index")
    tracks = sum(regional.values())
    reference = REFERENCES[event]
    return {
        "entering_digitization": int(entering),
        "digitized": int(digitized),
        "survival_fraction": digitized / entering if entering else None,
        "regional_si_tracks": regional,
        "si_tracks": int(tracks),
        "reference": reference,
        "tracks_over_reference_mean": tracks / reference["mean"],
        "difference_from_reference_mean": tracks - reference["mean"],
        "difference_in_reference_standard_deviations": (
            (tracks - reference["mean"]) / reference["std"] if reference["std"] else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    prepared = json.loads((root / "prepared" / "manifest.json").read_text())
    result = {
        "kind": "norm42_10pct_exact_training_row_reconstruction",
        "root": str(root),
        "prepared_manifest": prepared,
        "events": {event: read_event(root, event) for event in EVENTS},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("event                 entering  digitized survival  SiTracks  reference  ratio      z")
    for event in EVENTS:
        row = result["events"][event]
        print(f"{event:20s} {row['entering_digitization']:9d} {row['digitized']:10d} "
              f"{row['survival_fraction']:8.4f} {row['si_tracks']:9d} "
              f"{row['reference']['mean']:10.1f} {row['tracks_over_reference_mean']:6.3f} "
              f"{row['difference_in_reference_standard_deviations']:7.2f}")


if __name__ == "__main__":
    main()
