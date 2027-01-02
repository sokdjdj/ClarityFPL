"""
Cached, SHA-256-checksummed pre-deadline FPL availability archive loader.
Source: https://github.com/Randdalf/fplcache pinned at commit d6f7bacdabb7f86683a05e2250b97272c3f2e575

For each season (2023/24, 2024/25, 2025/26) and each GW 1..38:
  - Near-deadline variant: last snapshot strictly before events[gw].deadline_time
    whose decompressed JSON has events.find(is_next).id == gw.
  - T-48h variant: last snapshot <= deadline_time - 48h (strictly < deadline_time)
    used to audit transfer-velocity stability before deadline-day spikes.

Writes:
  .cache/fplcache-avail-{2324,2425,2526}.json
  .cache/fplcache-avail-{2324,2425,2526}-48h.json
  .cache/fplcache-manifest.json
"""
import concurrent.futures
import datetime as dt
import hashlib
import json
import lzma
import os
import re
import shutil
import statistics
import subprocess
import sys
import urllib.request
from typing import Dict, List, Optional, Tuple

COMMIT = "d6f7bacdabb7f86683a05e2250b97272c3f2e575"
REPO = "Randdalf/fplcache"
GH_BIN = shutil.which("gh")
CACHE_DIR = os.path.join(os.getcwd(), ".cache")
RAW_DIR = os.path.join(CACHE_DIR, "fplcache-raw")
LOCAL_REPO_DIR = os.path.join(CACHE_DIR, "fplcache-repo")
TREE_PATH = os.path.join(CACHE_DIR, "fplcache-tree-d6f7bac.json")


def _http_get_bytes(url: str, timeout: int = 30) -> bytes:
    headers = {"User-Agent": "ClarityFPL/6.2 (+availability-loader)"}
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()

PATH_RE = re.compile(r"^cache/(\d{4})/(\d{1,2})/(\d{1,2})/(\d{4})\.json\.xz$")

SEASONS = [
    ("2324", "2023/24", dt.datetime(2024, 5, 20, 0, 0, tzinfo=dt.timezone.utc)),
    ("2425", "2024/25", dt.datetime(2025, 5, 26, 0, 0, tzinfo=dt.timezone.utc)),
    ("2526", "2025/26", dt.datetime(2026, 5, 25, 0, 0, tzinfo=dt.timezone.utc)),
]


def parse_iso_utc(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tree_snapshots() -> List[Tuple[dt.datetime, str]]:
    if not os.path.exists(TREE_PATH):
        os.makedirs(CACHE_DIR, exist_ok=True)
        if GH_BIN:
            out = subprocess.check_output(
                [GH_BIN, "api", f"repos/{REPO}/git/trees/{COMMIT}?recursive=1"]
            )
        else:
            out = _http_get_bytes(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1")
        with open(TREE_PATH, "wb") as f:
            f.write(out)
    with open(TREE_PATH, "r") as f:
        tree = json.load(f)
    snaps: List[Tuple[dt.datetime, str]] = []
    for entry in tree.get("tree", []):
        p = entry.get("path", "")
        m = PATH_RE.match(p)
        if not m:
            continue
        y, mo, d, hhmm = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        hh, mm = int(hhmm[:2]), int(hhmm[2:])
        try:
            ts = dt.datetime(y, mo, d, hh, mm, tzinfo=dt.timezone.utc)
        except ValueError:
            continue
        snaps.append((ts, p))
    snaps.sort(key=lambda x: x[0])
    return snaps


def fetch_and_parse_snapshot(snap_path: str) -> dict:
    repo_file = os.path.join(LOCAL_REPO_DIR, snap_path)
    if os.path.exists(repo_file) and os.path.getsize(repo_file) > 100:
        with open(repo_file, "rb") as f:
            raw = f.read()
        return json.loads(lzma.decompress(raw))

    local_xz = os.path.join(RAW_DIR, snap_path.replace("/", "__"))
    if os.path.exists(local_xz) and os.path.getsize(local_xz) > 100:
        with open(local_xz, "rb") as f:
            raw = f.read()
    else:
        os.makedirs(RAW_DIR, exist_ok=True)
        if GH_BIN:
            raw = subprocess.check_output(
                [
                    GH_BIN,
                    "api",
                    "-H",
                    "Accept: application/vnd.github.raw",
                    f"repos/{REPO}/contents/{snap_path}?ref={COMMIT}",
                ]
            )
        else:
            raw = _http_get_bytes(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{snap_path}")
        tmp = local_xz + ".tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, local_xz)
    return json.loads(lzma.decompress(raw))


def compact_gw_record(
    gw: int,
    snap_ts: dt.datetime,
    snap_path: str,
    deadline_ts: dt.datetime,
    data: dict,
) -> dict:
    hours_before = round((deadline_ts - snap_ts).total_seconds() / 3600.0, 2)
    by_code: Dict[str, dict] = {}
    for el in data.get("elements", []):
        code = el.get("code")
        if code is None:
            continue
        # Prefer chance_of_playing_next_round for upcoming is_next GW
        chance = el.get("chance_of_playing_next_round")
        if chance is None:
            chance = el.get("chance_of_playing_this_round")
        sel_raw = el.get("selected_by_percent")
        try:
            sel = float(sel_raw) if sel_raw not in (None, "") else 0.0
        except (TypeError, ValueError):
            sel = 0.0
        cost_raw = el.get("now_cost")
        cost = round(float(cost_raw) / 10.0, 1) if cost_raw is not None else 0.0
        by_code[str(int(code))] = {
            "status": str(el.get("status") or "a"),
            "chance": int(chance) if chance is not None else None,
            "news": str(el.get("news") or ""),
            "sel": round(sel, 2),
            "trIn": int(el.get("transfers_in_event") or 0),
            "trOut": int(el.get("transfers_out_event") or 0),
            "penOrder": int(el["penalties_order"]) if el.get("penalties_order") is not None else None,
            "cost": cost,
        }
    return {
        "gw": gw,
        "snapshotPath": snap_path,
        "snapshotIso": snap_ts.isoformat().replace("+00:00", "Z"),
        "deadlineIso": deadline_ts.isoformat().replace("+00:00", "Z"),
        "hoursBeforeDeadline": hours_before,
        "totalPlayers": int(data.get("total_players") or 0),
        "byCode": by_code,
    }


def next_event_id(data: dict) -> Optional[int]:
    for e in data.get("events", []):
        if e.get("is_next"):
            return int(e["id"])
    return None


def find_season_reference_snapshot(
    snaps: List[Tuple[dt.datetime, str]], approx_end: dt.datetime
) -> Tuple[dt.datetime, str]:
    cands = [s for s in snaps if approx_end - dt.timedelta(days=20) <= s[0] <= approx_end + dt.timedelta(days=20)]
    if not cands:
        raise RuntimeError(f"No reference snapshot near {approx_end}")
    # Prefer closest before approx_end
    before = [s for s in cands if s[0] <= approx_end]
    return before[-1] if before else cands[0]


def resolve_gw_snapshot(
    snaps: List[Tuple[dt.datetime, str]],
    gw: int,
    deadline_ts: dt.datetime,
    min_hours_before: float,
    require_is_next: bool = True,
) -> Tuple[dt.datetime, str, dict]:
    cutoff = deadline_ts - dt.timedelta(hours=min_hours_before)
    # Candidate snapshots strictly before deadline (and <= cutoff for T-48h)
    idx_candidates = [
        i for i, (ts, _) in enumerate(snaps)
        if ts < deadline_ts and ts <= cutoff
    ]
    if not idx_candidates:
        raise RuntimeError(f"No snapshot found for GW{gw} before {cutoff.isoformat()}")
    # Walk backwards up to 12 snapshots to ensure is_next == gw (handles early flip)
    for back in range(min(12, len(idx_candidates))):
        ts, p = snaps[idx_candidates[-1 - back]]
        data = fetch_and_parse_snapshot(p)
        nxt = next_event_id(data)
        if not require_is_next or nxt == gw:
            assert ts < deadline_ts, f"Leakage violation: {ts} >= {deadline_ts}"
            return ts, p, data
        if nxt is not None and nxt < gw:
            # Already stepped before this GW became next; accept nearest earlier if needed
            break
    # Fallback: search forward slightly ONLY still strictly < deadline_ts if T-48h missed is_next
    raise RuntimeError(
        f"Could not match is_next=={gw} strictly before {deadline_ts.isoformat()} (cutoff={cutoff.isoformat()})"
    )


def main():
    snaps = load_tree_snapshots()
    print(f"Indexed {len(snaps)} snapshots from {REPO}@{COMMIT[:8]}")

    manifest: Dict[str, dict] = {
        "repo": REPO,
        "commit": COMMIT,
        "files": {},
    }
    all_hours_near: List[float] = []
    all_hours_48: List[float] = []
    total_matched_near = 0
    total_matched_48 = 0

    for slug, label, approx_end in SEASONS:
        ref_ts, ref_path = find_season_reference_snapshot(snaps, approx_end)
        ref_data = fetch_and_parse_snapshot(ref_path)
        events = sorted(
            [e for e in ref_data.get("events", []) if 1 <= int(e["id"]) <= 38 and e.get("deadline_time")],
            key=lambda e: int(e["id"]),
        )
        print(f"\n=== {label} ({len(events)} deadlines from {ref_path}) ===")

        near_gws: Dict[str, dict] = {}
        h48_gws: Dict[str, dict] = {}

        def process_near(ev: dict):
            gw = int(ev["id"])
            dl = parse_iso_utc(ev["deadline_time"])
            ts, p, data = resolve_gw_snapshot(snaps, gw, dl, min_hours_before=0.0, require_is_next=True)
            return str(gw), compact_gw_record(gw, ts, p, dl, data)

        def process_48(ev: dict):
            gw = int(ev["id"])
            dl = parse_iso_utc(ev["deadline_time"])
            try:
                ts, p, data = resolve_gw_snapshot(snaps, gw, dl, min_hours_before=48.0, require_is_next=True)
                return str(gw), compact_gw_record(gw, ts, p, dl, data)
            except Exception:
                # Some tight midweek GWs have <48h since previous GW deadline: fall back strictly to latest snapshot < deadline
                ts, p, data = resolve_gw_snapshot(snaps, gw, dl, min_hours_before=0.0, require_is_next=True)
                return str(gw), compact_gw_record(gw, ts, p, dl, data)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for k, rec in ex.map(process_near, events):
                near_gws[k] = rec
                all_hours_near.append(rec["hoursBeforeDeadline"])
                total_matched_near += 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for k, rec in ex.map(process_48, events):
                h48_gws[k] = rec
                all_hours_48.append(rec["hoursBeforeDeadline"])
                total_matched_48 += 1

        # Quick diagnostics on penalties_order & flag coverage
        pen_counts = [
            sum(1 for r in g["byCode"].values() if r["penOrder"] is not None)
            for g in near_gws.values()
        ]
        flagged_counts = [
            sum(1 for r in g["byCode"].values() if r["status"] != "a" or (r["chance"] is not None and r["chance"] < 100))
            for g in near_gws.values()
        ]
        hrs_near = [g["hoursBeforeDeadline"] for g in near_gws.values()]
        hrs_48 = [g["hoursBeforeDeadline"] for g in h48_gws.values()]
        print(
            f"  near: {len(near_gws)}/38 GWs, median {statistics.median(hrs_near):.1f}h pre-deadline "
            f"(min {min(hrs_near):.1f}h, max {max(hrs_near):.1f}h)"
        )
        print(
            f"  T-48h: {len(h48_gws)}/38 GWs, median {statistics.median(hrs_48):.1f}h pre-deadline "
            f"(min {min(hrs_48):.1f}h, max {max(hrs_48):.1f}h)"
        )
        print(
            f"  median penalties_order non-null: {statistics.median(pen_counts):.0f}/GW | "
            f"median flagged players: {statistics.median(flagged_counts):.0f}/GW"
        )

        for variant, payload in [("near", near_gws), ("48h", h48_gws)]:
            suffix = "" if variant == "near" else "-48h"
            fname = f"fplcache-avail-{slug}{suffix}.json"
            out_path = os.path.join(CACHE_DIR, fname)
            obj = {
                "repo": REPO,
                "commit": COMMIT,
                "season": label,
                "variant": variant,
                "gwCount": len(payload),
                "gws": payload,
            }
            with open(out_path, "w") as f:
                json.dump(obj, f)
            manifest["files"][fname] = {
                "season": label,
                "variant": variant,
                "gwCount": len(payload),
                "sha256": sha256_file(out_path),
            }

    manifest_path = os.path.join(CACHE_DIR, "fplcache-manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\nDONE: matched {total_matched_near}/114 near-deadline GWs "
        f"(median {statistics.median(all_hours_near):.1f}h) and "
        f"{total_matched_48}/114 T-48h GWs (median {statistics.median(all_hours_48):.1f}h)."
    )
    print(f"Manifest written -> {manifest_path}")


if __name__ == "__main__":
    main()
