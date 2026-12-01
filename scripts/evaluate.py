"""
Headless quantitative evaluation of the drone-chase simulators.

Runs a simulator version in PyBullet DIRECT mode (no GUI), faster than real
time, and logs per-control-tick metrics. Simulation time is step-based, so
results do not depend on how fast the host machine is.

Examples
--------
    python scripts/evaluate.py --version v2 --duration 120
    python scripts/evaluate.py --version v1 --duration 120
    python scripts/evaluate.py --version v2 --target-color blue
    python scripts/evaluate.py --version v2 --yolo-only      # ablation
    python scripts/evaluate.py --all                         # every scenario

Metrics (computed after a warm-up period)
-----------------------------------------
  separation      true 3-D chaser-target distance (m): mean / median / p95 / max
  tracking        % of vision ticks in TRACKING / PREDICTING / SEARCHING
  det_source      (v2 only) % of ticks where the detection came from YOLO vs.
                  the segmentation-mask fallback
  losses          number of TRACKING -> lost transitions and their durations
  clearance       minimum chaser-obstacle distance (m) and collision ticks
  vision_ms       wall-clock latency of the vision function per call
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = {
    "v1": os.path.join(ROOT, "src", "sim_v1_hsv.py"),
    "v2": os.path.join(ROOT, "src", "sim_v2_yolo_kf.py"),
}
COLORS = {
    "red":   [1.0, 0.1, 0.1, 1.0],
    "blue":  [0.1, 0.3, 1.0, 1.0],
    "green": [0.1, 0.8, 0.2, 1.0],
    "grey":  [0.5, 0.5, 0.5, 1.0],
}


def load_sim(version, path=None):
    name = f"sim_{version}"
    spec = importlib.util.spec_from_file_location(name, path or SRC[version])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(version, duration, warmup, target_color, yolo_only, mod=None, trace_path=None):
    mod = mod or load_sim(version)
    p = mod.p

    # ── Wrap the vision function to time it (and optionally ablate) ──
    vis_name = "run_vision_yolo" if version == "v2" else "run_vision"
    orig_vision = getattr(mod, vis_name)
    latencies = []

    def timed_vision(bgr, depth, seg_buf=None, target_id=-1):
        if yolo_only:                       # disable seg verification + fallback
            seg_buf, target_id = None, -1
        t0 = time.perf_counter()
        out = orig_vision(bgr, depth, seg_buf=seg_buf, target_id=target_id)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        return out

    setattr(mod, vis_name, timed_vision)

    np.random.seed(0)                       # ground-texture noise -> repeatable runs
    env = mod.DroneChaseSim(render_mode="direct")
    env.reset()
    if target_color != "red":
        p.changeVisualShape(env._target_id, -1, rgbaColor=COLORS[target_color])

    n_steps = int(duration * mod.PHYSICS_HZ)
    warm_steps = int(warmup * mod.PHYSICS_HZ)
    log = []
    wall0 = time.time()

    for k in range(1, n_steps + 1):
        env.step(0)
        if k % mod.CTRL_DECIMATION != 0 or k <= warm_steps:
            continue
        c_pos, _ = p.getBasePositionAndOrientation(env._chaser_id)
        t_pos, _ = p.getBasePositionAndOrientation(env._target_id)
        c_pos, t_pos = np.array(c_pos), np.array(t_pos)
        sep = float(np.linalg.norm(t_pos - c_pos))

        # Geometric bearing error between camera heading and the true target.
        true_bearing = math.atan2(t_pos[1] - c_pos[1], t_pos[0] - c_pos[0])
        berr = (true_bearing - env._wp_commander.yaw + math.pi) % (2 * math.pi) - math.pi

        clearance, contact = 99.0, False
        for oid in env._obstacle_ids:
            cps = p.getClosestPoints(env._chaser_id, oid, distance=3.0)
            if cps:
                d = min(cp[8] for cp in cps)
                clearance = min(clearance, d)
                if d <= 0.0:
                    contact = True

        log.append({
            "t": k * mod.DT,
            "sep": sep,
            "state": env._target_memory.state,
            "src": getattr(mod, "LAST_DETECTION_SOURCE", None),
            "bearing_err_deg": math.degrees(abs(berr)),
            "clearance": clearance,
            "contact": contact,
            "chaser_speed": float(np.linalg.norm(p.getBaseVelocity(env._chaser_id)[0])),
            "cx": c_pos[0], "cy": c_pos[1], "cz": c_pos[2],
            "tx": t_pos[0], "ty": t_pos[1], "tz": t_pos[2],
        })

    wall = time.time() - wall0
    env.close()
    if trace_path:
        with open(trace_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
            w.writeheader()
            for r in log:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in r.items()})
    setattr(mod, vis_name, orig_vision)
    return summarize(log, latencies, version, duration, warmup, target_color,
                     yolo_only, wall)


def summarize(log, latencies, version, duration, warmup, color, yolo_only, wall):
    sep = np.array([r["sep"] for r in log])
    states = [r["state"] for r in log]
    n = len(log)
    pct = lambda c: round(100.0 * c / n, 1)

    # Loss episodes: consecutive non-TRACKING runs that start after a TRACKING tick.
    dt_tick = log[1]["t"] - log[0]["t"] if n > 1 else 0
    losses, cur, prev = [], 0, "TRACKING"
    for s in states:
        if s != "TRACKING":
            cur += 1
        elif cur:
            losses.append(cur * dt_tick); cur = 0
        prev = s
    if cur:
        losses.append(cur * dt_tick)

    res = {
        "scenario": {
            "version": version, "target_color": color, "yolo_only": yolo_only,
            "sim_seconds": duration, "warmup_s": warmup, "ticks": n,
        },
        "separation_m": {
            "mean": round(float(sep.mean()), 3),
            "median": round(float(np.median(sep)), 3),
            "p95": round(float(np.percentile(sep, 95)), 3),
            "max": round(float(sep.max()), 3),
            "within_3m_pct": pct(int((sep < 3.0).sum())),
        },
        "state_pct": {s: pct(states.count(s)) for s in ("TRACKING", "PREDICTING", "SEARCHING")},
        "losses": {
            "count": len(losses),
            "mean_duration_s": round(float(np.mean(losses)), 2) if losses else 0.0,
            "max_duration_s": round(float(np.max(losses)), 2) if losses else 0.0,
        },
        "bearing_error_deg": {
            "median": round(float(np.median([r["bearing_err_deg"] for r in log])), 1),
            "p95": round(float(np.percentile([r["bearing_err_deg"] for r in log], 95)), 1),
        },
        "obstacles": {
            "min_clearance_m": round(min(r["clearance"] for r in log), 3),
            "contact_ticks": sum(r["contact"] for r in log),
        },
        "chaser_speed_mps": {
            "mean": round(float(np.mean([r["chaser_speed"] for r in log])), 2),
            "max": round(float(np.max([r["chaser_speed"] for r in log])), 2),
        },
        "vision_ms": {
            "mean": round(float(np.mean(latencies[10:])), 2),
            "p95": round(float(np.percentile(latencies[10:], 95)), 2),
        },
        "wall_clock_s": round(wall, 1),
    }
    if version == "v2":
        srcs = [r["src"] for r in log]
        res["detection_source_pct"] = {
            "yolo": pct(srcs.count("yolo")),
            "seg_fallback": pct(srcs.count("seg")),
            "none": pct(srcs.count(None)),
        }
    return res


SCENARIOS = [
    # (name, version, color, yolo_only)
    ("v1_red",           "v1", "red",  False),
    ("v1_blue",          "v1", "blue", False),
    ("v2_red",           "v2", "red",  False),
    ("v2_blue",          "v2", "blue", False),
    ("v2_red_yolo_only", "v2", "red",  True),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    ap.add_argument("--duration", type=float, default=120.0, help="simulated seconds")
    ap.add_argument("--warmup", type=float, default=5.0, help="seconds excluded from metrics")
    ap.add_argument("--target-color", choices=list(COLORS), default="red")
    ap.add_argument("--yolo-only", action="store_true",
                    help="v2 ablation: disable segmentation verification/fallback")
    ap.add_argument("--all", action="store_true", help="run every scenario in SCENARIOS")
    ap.add_argument("--src", help="evaluate this simulator file instead of the default "
                                  "for --version (e.g. an older revision)")
    ap.add_argument("--name", help="result file name (default derived from options)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    todo = SCENARIOS if args.all else [(
        args.name or f"{args.version}_{args.target_color}"
        + ("_yolo_only" if args.yolo_only else ""),
        args.version, args.target_color, args.yolo_only)]

    mods = {}
    for name, ver, color, yo in todo:
        if ver not in mods:
            mods[ver] = load_sim(ver, None if args.all else args.src)
        print(f"\n=== {name} ({args.duration:.0f} s simulated) ===", flush=True)
        res = run(ver, args.duration, args.warmup, color, yo, mod=mods[ver],
                  trace_path=os.path.join(args.out, f"{name}_trace.csv"))
        print(json.dumps(res, indent=2), flush=True)
        with open(os.path.join(args.out, f"{name}.json"), "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
