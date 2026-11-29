#!/usr/bin/env python3
"""Digitization merging and per-track hit usage of one reconstructed event.

Digitization (from digi_output.edm4hep.root), per tracker collection:
SimTrackerHits in, digitized hits out, and SIM hits per digitized hit through
the digi-to-SIM relations.  The v3 digitizer maps each surviving SIM hit to
its own digitized hit (one SIM hit per digitized hit), so piled-up hits are
not merged here; they reach the CKF as separate hits on the same spot.

Reconstruction (SiTracks of the unsplit or five theta-region CKF outputs):
tracks, hits per track, digitized hits available and used, and the fraction
of used hits shared by more than one track.
"""

import argparse
import json
from pathlib import Path

import numpy as np


DIGI = (
    ("VXDBarrelHits", "VXDBarrelHitsRelations", "VertexBarrelCollection"),
    ("VXDEndcapHits", "VXDEndcapHitsRelations", "VertexEndcapCollection"),
    ("ITBarrelHits", "ITBarrelHitsRelations", "InnerTrackerBarrelCollection"),
    ("ITEndcapHits", "ITEndcapHitsRelations", "InnerTrackerEndcapCollection"),
    ("OTBarrelHits", "OTBarrelHitsRelations", "OuterTrackerBarrelCollection"),
    ("OTEndcapHits", "OTEndcapHitsRelations", "OuterTrackerEndcapCollection"),
)
REGIONS = ("theta_000_030", "theta_030_070", "theta_070_110", "theta_110_150", "theta_150_180")
QUANTILES = (10, 25, 50, 75, 90)
MAX_HITS_BIN = 30


def one_event(tree, branch):
    values = tree[branch].array(library="np")
    if len(values) != 1:
        raise ValueError(f"expected one event, found {len(values)}")
    return np.asarray(values[0])


def digitization(path):
    import uproot
    rows = {}
    with uproot.open(path) as root:
        tree = root["events"]
        for digi, relation, sim in DIGI:
            n_digi = len(one_event(tree, f"{digi}/{digi}.cellID"))
            n_sim = len(one_event(tree, f"{sim}/{sim}.cellID"))
            source = one_event(tree, f"_{relation}_from/_{relation}_from.index")
            target = one_event(tree, f"_{relation}_to/_{relation}_to.index")
            if len(source) and (source.max() >= n_digi or target.max() >= n_sim):
                source, target = target, source
            if len(source) and (source.max() >= n_digi or target.max() >= n_sim):
                raise ValueError(f"{relation}: indices outside {digi}/{sim}")
            per_digi = np.bincount(source, minlength=n_digi) if n_digi else np.zeros(0, int)
            rows[sim] = {
                "sim_hits": n_sim,
                "digi_hits": n_digi,
                "sim_hits_linked": int(len(np.unique(target))),
                "sim_per_digi_mean": float(per_digi.mean()) if n_digi else None,
                "digi_with_multiple_sim_fraction": float(np.mean(per_digi > 1)) if n_digi else None,
            }
    total = {key: sum(r[key] for r in rows.values())
             for key in ("sim_hits", "digi_hits", "sim_hits_linked")}
    total["digi_over_sim"] = total["digi_hits"] / total["sim_hits"] if total["sim_hits"] else None
    return {"collections": rows, "total": total}


def region_tracks(path):
    import uproot
    with uproot.open(path) as root:
        tree = root["events"]
        selected = one_event(tree, "SiTracks_objIdx/SiTracks_objIdx.index").astype(np.int64)
        begin = one_event(tree, "AllTracks/AllTracks.trackerHits_begin").astype(np.int64)
        end = one_event(tree, "AllTracks/AllTracks.trackerHits_end").astype(np.int64)
        chi2 = one_event(tree, "AllTracks/AllTracks.chi2").astype(float)
        ndf = one_event(tree, "AllTracks/AllTracks.ndf").astype(float)
        holes = one_event(tree, "AllTracks/AllTracks.Nholes").astype(float)
        hit_index = one_event(tree, "_AllTracks_trackerHits/_AllTracks_trackerHits.index").astype(np.int64)
        hit_collection = one_event(
            tree, "_AllTracks_trackerHits/_AllTracks_trackerHits.collectionID").astype(np.int64)
        # Theta-region outputs carry the region's <digi>Split hits; unsplit
        # outputs carry the digitized collections themselves.
        names = [f"{digi}Split" if f"{digi}Split" in tree else digi for digi, _, _ in DIGI]
        available = sum(len(one_event(tree, f"{name}/{name}.cellID")) for name in names)
    n_hits = end[selected] - begin[selected]
    refs = [np.arange(b, e) for b, e in zip(begin[selected], end[selected])]
    refs = np.concatenate(refs) if refs else np.zeros(0, np.int64)
    pairs = hit_collection[refs] << 32 | hit_index[refs]
    _, uses = np.unique(pairs, return_counts=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        reduced = chi2[selected] / ndf[selected]
    return {"n_hits": n_hits, "uses": uses, "available": int(available),
            "reduced_chi2": reduced, "holes": holes[selected]}


def reconstruction(arm_dir, mode):
    arm_dir = Path(arm_dir)
    if mode == "unsplit":
        paths = [arm_dir / "unsplit_reco" / "reco_output.edm4hep.root"]
    else:
        paths = [arm_dir / "theta_reco" / r / "reco_output.edm4hep.root" for r in REGIONS]
    parts = [region_tracks(path) for path in paths]
    n_hits = np.concatenate([p["n_hits"] for p in parts])
    uses = np.concatenate([p["uses"] for p in parts])
    chi2 = np.concatenate([p["reduced_chi2"] for p in parts])
    holes = np.concatenate([p["holes"] for p in parts])
    available = sum(p["available"] for p in parts)
    finite = np.isfinite(chi2)
    return {
        "tracks": int(len(n_hits)),
        "hits_per_track_mean": float(n_hits.mean()) if len(n_hits) else None,
        "hits_per_track_quantiles": ({str(q): float(np.percentile(n_hits, q)) for q in QUANTILES}
                                     if len(n_hits) else None),
        "hits_per_track_histogram": np.bincount(np.minimum(n_hits, MAX_HITS_BIN),
                                                minlength=MAX_HITS_BIN + 1).tolist(),
        "hit_references": int(n_hits.sum()),
        "unique_hits_used": int(len(uses)),
        "available_hits": int(available),
        "used_fraction": float(len(uses) / available) if available else None,
        "shared_hit_fraction": float(np.mean(uses > 1)) if len(uses) else None,
        "tracks_per_used_hit": float(uses.mean()) if len(uses) else None,
        "reduced_chi2_median": float(np.median(chi2[finite])) if finite.any() else None,
        "holes_mean": float(holes.mean()) if len(holes) else None,
    }


def analyze(entry):
    return {**entry, "digitization": digitization(entry["digi"]),
            "reconstruction": reconstruction(entry["arm_dir"], entry["mode"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1,
                        help="analyze entries index, index + stride, ...")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    entries = json.loads(args.spec.read_text())["entries"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for number in range(args.index, len(entries), args.stride):
        entry = entries[number]
        output = args.output_dir / f"{number:04d}.json"
        if output.exists():
            continue
        print(f"{number}: {entry['point']} {entry['arm']} {entry['event_id']}", flush=True)
        result = analyze(entry)
        partial = output.with_suffix(".partial")
        partial.write_text(json.dumps(result, indent=2) + "\n")
        partial.replace(output)


if __name__ == "__main__":
    main()
