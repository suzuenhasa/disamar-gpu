#!/usr/bin/env python3
"""
Zero-Disk Copernicus S3 Streaming Batch Runner for the 10-Day Australian Black Summer Peak
(Dec 28, 2019 - Jan 6, 2020 | SE Australia + Tasmania + Tasman Sea + New Zealand)

Streams L1B RA_BD6 + RA_BD3 + IR_UVN directly over S3 Range GETs via disamar-swath-gpu --bbox
(0.00 GB raw L1B saved to disk; ~85-90% less network traffic via regional scanline skipping!)
"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time

SWATH_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(SWATH_DIR, "cache", "black_summer_products.csv")
OUT_DIR = os.path.join(SWATH_DIR, "out", "black_summer")
IR_UVN_S3 = (
    "s3://eodata/Sentinel-5P/TROPOMI/L1B_IR_UVN/2019/12/31/"
    "S5P_RPRO_L1B_IR_UVN_20191231T011147_20191231T025317_11473_03_020100_20220717T021052.nc"
)
REF_DT = datetime.datetime(2019, 12, 28, 0, 0, 0)


def s3_l1b_url(band: str, date_str: str, filename: str) -> str:
    yyyy, mm, dd = date_str.split("-")
    return f"s3://eodata/Sentinel-5P/TROPOMI/L1B_RA_BD{band}/{yyyy}/{mm}/{dd}/{filename}"


def parse_iso_hr(s: str) -> float:
    dt = datetime.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")
    return (dt - REF_DT).total_seconds() / 3600.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-date", default="2019-12-28")
    ap.add_argument("--end-date", default="2020-01-06")
    ap.add_argument("--min-dom-pct", type=float, default=10.0)
    ap.add_argument("--orbits-json", default="", help="Optional pre-resolved JSON list of orbits (e.g. cache/black_summer_40_orbits.json)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--bbox", default="-48,-20,138,180")
    ap.add_argument("--mode", default="warp4_oss")
    ap.add_argument("--limit", type=int, default=0, help="If >0, process at most N orbits (for quick smoke test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    if args.orbits_json:
        raw_list = json.load(open(args.orbits_json))
        for r in raw_list:
            if not (args.start_date <= r["date"] <= args.end_date):
                continue
            jobs.append({
                "date": r["date"],
                "orbit": str(r["orbit"]),
                "dom_pct": 100.0,
                "east_pct": 100.0,
                "t_start_hr": r["t_start_hr"],
                "t_end_hr": r["t_end_hr"],
                "t_mid_hr": r["t_mid_hr"],
                "s3_bd6": r["s3_bd6"],
                "s3_bd3": r["s3_bd3"],
                "nc_out": os.path.join(out_dir, f"orbit_{r['orbit']}_{r['date'].replace('-', '')}.nc"),
            })
    else:
        rows = list(csv.DictReader(open(CSV_PATH)))
        by_orb = {}
        for r in rows:
            if args.start_date <= r["date"] <= args.end_date and r["band"] in ("3", "6"):
                by_orb.setdefault((r["date"], r["orbit"]), {})[r["band"]] = r

        for (d, orb), bands in sorted(by_orb.items()):
            if "3" not in bands or "6" not in bands:
                continue
            r6 = bands["6"]
            r3 = bands["3"]
            dom_pct = float(r6["domain_pct"])
            if dom_pct < args.min_dom_pct:
                continue
            t0_hr = parse_iso_hr(r6["start_utc"])
            t1_hr = parse_iso_hr(r6["end_utc"])
            t_mid = t0_hr + 0.35 * (t1_hr - t0_hr)
            jobs.append({
                "date": d,
                "orbit": orb,
                "dom_pct": dom_pct,
                "east_pct": float(r6["east_coast_pct"]),
                "t_start_hr": round(t0_hr, 4),
                "t_end_hr": round(t1_hr, 4),
                "t_mid_hr": round(t_mid, 4),
                "s3_bd6": s3_l1b_url("6", d, r6["filename"]),
                "s3_bd3": s3_l1b_url("3", d, r3["filename"]),
                "nc_out": os.path.join(out_dir, f"orbit_{orb}_{d.replace('-', '')}.nc"),
            })

    if args.limit > 0:
        jobs = jobs[:args.limit]

    print(f"[BLACK-SUMMER] {len(jobs)} zero-disk S3 orbits queued ({args.start_date} .. {args.end_date}, bbox={args.bbox}, mode={args.mode})", flush=True)
    t_all = time.time()
    completed = []

    for idx, j in enumerate(jobs, 1):
        nc_out = j["nc_out"]
        if os.path.exists(nc_out) and os.path.getsize(nc_out) > 100_000 and not args.force:
            print(f"  [{idx:02d}/{len(jobs)}] SKIP (cached) orbit {j['orbit']} ({j['date']}, {os.path.getsize(nc_out)/1e6:.1f} MB)", flush=True)
            completed.append(j)
            continue

        cmd = [
            os.path.join(SWATH_DIR, "bin", "disamar-swath-gpu"),
            "--l1b", j["s3_bd6"],
            "--l1b-b3", j["s3_bd3"],
            "--ir-uvn", IR_UVN_S3,
            "--lut", os.path.join(SWATH_DIR, "cache", "o2a_oss_bundle.bin"),
            "--isrf", os.path.join(SWATH_DIR, "cache", "band6_isrf_448.bin"),
            "--dem", os.path.join(SWATH_DIR, "cache", "global_dem_025deg.bin"),
            "--mode", args.mode,
            "--phase", "auto",
            "--full-spec", "1",
            "--warm-start", "1",
            "--spatial-mrf", "1",
            "--cloud-3d-adj", "1",
            "--twolayer", "1",
            "--aai-min", "-999",
            "--uv-ler-max", "0.38",
            "--bbox", args.bbox,
            "--nc-out", nc_out,
        ]
        print(f"\n[{idx:02d}/{len(jobs)}] Streaming orbit {j['orbit']} ({j['date']}, dom={j['dom_pct']:.0f}%, east={j['east_pct']:.0f}%) ...", flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, cwd=SWATH_DIR, capture_output=True, text=True)
        dt = time.time() - t0
        if res.returncode != 0:
            print(f"  [ERROR] orbit {j['orbit']} rc={res.returncode} ({dt:.1f}s):", flush=True)
            print(res.stdout[-1200:], flush=True)
            print(res.stderr[-800:], flush=True)
            continue

        # Print concise summary lines
        for line in res.stdout.splitlines():
            if any(tag in line for tag in ("[BBOX]", "[UV-BD3-CPP]", "[S5P-HDF5]", "[PURE-L1B", "[RETRIEVE]", "[NETCDF]", "[S3-VFD]")):
                print("  " + line, flush=True)
        sz_mb = os.path.getsize(nc_out) / 1e6 if os.path.exists(nc_out) else 0.0
        print(f"  -> OK in {dt:.1f}s ({sz_mb:.1f} MB on disk, 0.00 GB raw L1B!)", flush=True)
        completed.append(j)

    manifest_path = os.path.join(out_dir, "manifest_orbits.json")
    with open(manifest_path, "w") as f:
        json.dump({"ref_utc": "2019-12-28T00:00:00Z", "bbox": args.bbox, "orbits": completed}, f, indent=2)
    print(f"\n[BLACK-SUMMER] Finished {len(completed)}/{len(jobs)} orbits in {(time.time() - t_all)/60.0:.1f} min -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
