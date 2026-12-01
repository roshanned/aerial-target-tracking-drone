# Aerial Target Detection & Tracking Using a Drone

A drone-chasing-a-drone simulation in **PyBullet**. A "chaser" quadrotor uses its onboard camera to detect a moving "target" drone and follows it at a set distance. It avoids buildings and trees on the way and re-acquires the target after it is hidden.

B.Tech Project **BTP-2023-124**, IIIT Hyderabad. Team: Gautam Gandhi, Deepak Pandey, Parth Tokekar, Kondabattini Roshan.

![Simulation: PyBullet world (right) and chaser's onboard camera with HUD (top-left)](report/images/sim_environment_v1.jpeg)

**Demo video:** [Google Drive](https://drive.google.com/file/d/13oFV-DzfM-06K62bpCPM3msN7yRUwSZP/view?usp=drive_link) · **Final report:** [report/BTP_Final_Report.pdf](report/BTP_Final_Report.pdf) · **Mid-eval slides:** [presentation/](presentation/BTP-1_Mid_Presentation.pdf)

---

## Highlights

- **Closed-loop perception → control pipeline.** YOLOv8-nano detection, a Kalman filter on the detection, image-based visual servoing, a PD position controller, and artificial-potential-field obstacle avoidance using 48 ray casts.
- **Occlusion handling.** A `TRACKING → PREDICTING → SEARCHING` state machine back-projects detections into 3-D with a pinhole model, extrapolates the target's velocity, and runs a camera-sweep and orbit search when the target is lost.
- **Measured, not eyeballed.** A headless evaluation harness ([scripts/evaluate.py](scripts/evaluate.py)) runs the simulator faster than real time and reports tracking time, separation, track losses, obstacle clearance and detection source.
- **Debugged with data.** The evaluation showed that the v2 we first submitted lost the target repeatedly. One depth reading from the sky behind the thin drone frame sent the chaser after a phantom target 50 m away. Five targeted fixes raised time-in-tracking from **11.5% → 74.5%** and cut the median chaser–target distance from **287 m → 3.90 m**, with a target 2.2× faster than at mid-evaluation.

## Results

90 s scripted chase per configuration (first 5 s excluded). The target in v2 moves at 1.42 m/s on average (2.10 m/s peak); in v1 it moves at 0.65 m/s. Reproduce with `python scripts/evaluate.py --all`.

| Metric | v1 HSV (red) | v1 HSV (blue target) | v2 as submitted | **v2 final** | **v2 final (blue target)** | v2 YOLO-only ablation¹ |
|---|---|---|---|---|---|---|
| Time in TRACKING | 0.0% | 0.0% | 11.5% | **74.5%** | **75.0%** | 82.5% |
| Median separation (target 2 m) | 470 m | 4.38 m | 287 m | **3.90 m** | **3.84 m** | 6.88 m |
| 95th-pct separation | 739 m | 7.04 m | 652 m | **8.04 m** | **5.42 m** | 13.3 m |
| Track losses | 1 | 1 | 6 | **34** | **25** | 631 |
| Min. obstacle clearance | 0.04 m | 0.16 m | -0.00 m | **-0.02 m** | **-0.02 m** | 0.00 m |
| Detections from YOLO | – | – | 1.5% | 8.5% | 7.5% | 82.5% |

![Separation over time](results/separation_vs_time.png)

**An honest caveat.** The off-the-shelf YOLOv8n weights are trained on COCO, which has no drone class, and our simulated drone is an untextured "+" shape. So most v2 detections come from the fallback that uses PyBullet's segmentation mask, which is simulator ground truth.

¹ In the YOLO-only ablation, unverified YOLO boxes on trees and buildings are accepted as the target. Its high "tracking" figure is therefore not meaningful: the chaser follows the wrong objects, and the separation numbers show it. Fine-tuning YOLO on drone imagery is the top item for the hardware phase.

The final v2 also grazes obstacles briefly (0.35 s of contact in the red-target run and 3.5 s in the blue-target run). The potential field is a soft constraint.

## How it works

```
 Camera (RGB, depth, seg) ─► YOLOv8n ─► seg-mask check / fallback ─► Kalman filter
                                                                        │ pixel + depth
 48 ray casts ─► potential-field repulsion ──┐                          ▼
                                             └──► Waypoint commander (visual servo)
                    Target memory (TRACKING / PREDICTING / SEARCHING) ──┘   │ waypoint
                                                                            ▼
                                       PD position + altitude controller ─► forces on chaser
```

| Stage | What it does | Based on |
|---|---|---|
| Detection | YOLOv8n; highest-confidence box verified against the target's segmentation ID; seg-mask fallback; 10th-percentile box depth | Redmon et al. 2016; Ultralytics YOLOv8; Alshaer et al. 2025 |
| Filtering | Constant-velocity Kalman filter on the box centre (state `[cx, cy, vx, vy]`) | Kalman 1960; Alshaer et al. 2025 |
| Visual servo | Pixel error → camera yaw and altitude; depth error → forward motion; 2 m stand-off | Chaumette & Hutchinson 2006; Wang & Shi 2022 |
| Occlusion | Pinhole back-projection to 3-D, EMA velocity with outlier gating, 1.5 s extrapolation, then ±90° sweep / 360° orbit search | Akhloufi et al. 2019 |
| Avoidance | 16 × 3 rays, 4 m range, Khatib repulsion, capped at 1.5 m | Khatib 1986; Budiyanto et al. 2015 |
| Control | PD on altitude (thrust) and XY (force limited by max tilt), applied in world frame | Salih et al. 2010 |

The details, equations and full literature review are in the [final report](report/BTP_Final_Report.pdf).

## Quick start

Python 3.9–3.12. A CUDA GPU is optional but makes YOLO fast.

```bash
git clone https://github.com/roshanned/aerial-target-tracking-drone.git
cd aerial-target-tracking-drone
pip install -r requirements.txt

python src/sim_v2_yolo_kf.py      # final version (YOLOv8 + Kalman filter)
python src/sim_v1_hsv.py          # mid-evaluation version (HSV colour detection)
```

`yolov8n.pt` is downloaded automatically on first run. Two windows open: the PyBullet 3-D view and the chaser's camera feed.

| Key | Action |
|---|---|
| `M` | Toggle target between scripted path and manual control |
| Arrow keys | Move the target (manual mode) |
| `R` / `F` | Target up / down |
| `Q` (camera window) | Quit |

### Reproduce the evaluation

```bash
python scripts/evaluate.py --all                 # all 6 scenarios -> results/*.json, *_trace.csv
python scripts/evaluate.py --version v2 --target-color blue --duration 60
python scripts/evaluate.py --version v2 --yolo-only
python scripts/plot_results.py                   # -> results/*.png
```

## Repository layout

```
src/
  sim_v1_hsv.py          v1 – HSV colour detection (mid-evaluation)
  sim_v2_yolo_kf.py      v2 – YOLOv8 + Kalman filter + fixes (final)
scripts/
  evaluate.py            headless quantitative evaluation
  plot_results.py        figures from the evaluation traces
results/                 metrics (JSON), per-tick traces (CSV), plots
report/                  final report (LaTeX source + PDF)
presentation/            mid-evaluation slides (Beamer source + PDF)
```

The original v2 submission is preserved at git tag [`v2-as-submitted`](../../tree/v2-as-submitted). The fixes are marked `[fix]` in the source and described in Section 5.4 of the report.

## Limitations and next steps

- Fine-tune YOLOv8 on drone images and remove the segmentation-mask fallback, which is simulator-only.
- Switch to full quadrotor attitude and motor dynamics with a body-fixed camera (e.g. `gym-pybullet-drones`).
- Use an EKF/IMM on the target's 3-D state, and add sensor noise and domain randomisation for Sim2Real.
- Hardware phase: deploy on a real drone pair with an onboard computer (e.g. Jetson).

## References

1. N. Alshaer, R. Abdelfatah, T. Ismail, H. Mahmoud, "Vision-based UAV detection and tracking using deep learning and Kalman filter," *Computational Intelligence*, 41(1), e70026, 2025.
2. M. A. Akhloufi, S. Arola, A. Bonnet, "Drones chasing drones: Reinforcement learning and deep search area proposal," *Drones*, 3(3), 58, 2019.
3. J. Li, D. H. Ye, M. Kolsch, J. P. Wachs, C. A. Bouman, "Fast and robust UAV to UAV detection and tracking from video," *IEEE Trans. Emerging Topics in Computing*, 10(3), 2022.
4. R. A. Khan et al., "AgilePilot: DRL-based drone agent for real-time motion planning in dynamic environments by leveraging object detection," ICUAS 2025, arXiv:2502.06725.
5. A. L. Salih et al., "Flight PID controller design for a UAV quadrotor," *Scientific Research and Essays*, 5(23), 2010.
6. O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots," *IJRR*, 5(1), 1986.
7. A. Budiyanto et al., "UAV obstacle avoidance using potential field under dynamic environment," ICCEREC 2015.
8. F. Chaumette, S. Hutchinson, "Visual servo control, Part I: Basic approaches," *IEEE RAM*, 13(4), 2006.
9. H. Wang, Y. Shi, "Design of UAV target tracking controller based on visual servo," *J. Phys.: Conf. Ser.*, 2246, 012051, 2022.
10. H. H. A. Kadouf, Y. M. Mustafah, "Colour-based object detection and tracking for autonomous quadrotor UAV," *IOP Conf. Ser.: Mater. Sci. Eng.*, 53, 2013.
11. R. E. Kalman, "A new approach to linear filtering and prediction problems," 1960. · J. Redmon et al., "You only look once," CVPR 2016. · Ultralytics YOLOv8, 2023. · E. Coumans, Y. Bai, PyBullet.
