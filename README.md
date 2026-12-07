# EgoUMI: UMI pinch gripper + ArUco head-camera tracking


A non-powered, UMI-style handheld gripper that you close with a thumb + index pinch, tracked with ArUco markers
from an egocentric **head** camera, so that human demonstrations can become robot-learning datasets. There is one
gripper per hand (right and left, each with its own marker IDs), used alone or both at once.

It builds on my [**h2r_collection**](https://github.com/ravikola02/h2r_collection) pipeline (egocentric head video →
HaWoR hand pose + head SLAM → LeRobot dataset). The goal is a `--source gripper` mode there that replaces the
HaWoR hand pose with the gripper pose from the markers and keeps HaWoR's head-camera SLAM
([plan](docs/h2r_gripper_plan.md)).

[![Real capture: egocentric head recording, side view and ego view of the reconstructed gripper and head camera](assets/preview_real.gif)](assets/preview_real.mp4)

*Real capture, pick-and-place episode ([mp4](assets/preview_real.mp4)). **Left, RECORDING:** the egocentric head
camera (DJI Osmo Nano, 4:3). **Middle, side view / right, ego view (chase camera behind the head):** the gripper pose
from the ArUco markers (purple, with its TCP path) and the head camera from masked DROID-SLAM (orange, with its path).
Bottom: gripper TCP position (x, y, z) and the jaw width from
the gripper camera. No ground truth here; the 3D views are levelled with the gripper's own up axis and the table plane
is placed approximately (display only).*

[![Real two-gripper capture: head recording with both reconstructed grippers, front view and ego view](assets/preview_dual.gif)](assets/preview_dual.mp4)

*Real two-gripper capture, box-folding episode ([mp4](assets/preview_dual.mp4), made with `scripts/dual_preview.py`).
**Left:** the head camera with both reconstructed grippers overlaid. **Middle, front view / right, ego view:** right
gripper purple, left gripper cyan, head camera orange, in a gravity-aligned table frame (display only). Head camera
only, no wrist cameras in this test.*

[![Simulated capture: head recording, side view and ego view with ground truth, TCP error and jaw width](assets/preview_pick_place.gif)](assets/preview_pick_place.mp4)

*Simulated pick-and-place through the same pipeline ([mp4](assets/preview_pick_place.mp4)): a rendered 3-camera
capture, ArUco pose from the head camera, head motion from masked DROID-SLAM, jaw width from the gripper camera.
Estimate in purple, ground truth in green. TCP error median 5.0 mm / p90 8.9 mm (SLAM included), jaw width within
0.9 mm. Debug style, which overlays the estimate on the frame with per-tag detail:
[wrist-roll episode](assets/preview_roll.mp4) (4.4 / 7.2 mm).
Made with `scripts/episode_preview.py` + `scripts/preview_gripper.py --style presentation --ego`.*

## What's here
| Part | Status |
|---|---|
| `cad/`: gripper derived from the [Stanford UMI](https://umi-gripper.github.io/) CAD; pistol grip kept, trigger replaced by a thumb ring and an index ring on the finger holders; mirrors removed to make room for tags | CAD done and collision-checked, print files for a Bambu H2D in `cad/out_v3` ([print notes](docs/PRINT_NOTES.md)); **default top cover: the DJI action-cam cover** with the Osmo Nano hat-clip bracket (`cad/build_v4.py`, print files from `cad/export_dji_cover.py`), replacing the GoPro cover; printed and used for real captures |
| `sim/`: synthetic head-camera episodes (textured CAD, ArUco stickers, hand stand-in, wood-grain table, object, head bob, tremor, blur, noise) in HaWoR's frame layout, with ground truth | working |
| `umi_pipe/` + `scripts/gripper_pose.py`: subpixel ArUco → multi-tag PnP (SQPNP + LM, outlier rejection, single-tag disambiguation) → joint body + jaw refinement → jaw width → world TCP pose | working in sim and on real captures (body pose found in every frame of the real episode above, 2–3 px reprojection most of the time) |
| `scripts/preview_gripper.py` (+ `scripts/episode_preview.py` for a collection episode): the previews above, the gripper counterpart of HaWoR's MANO cam/world visualisation; side view, `--ego` chase view; runs on real episodes without ground truth | working |
| `collection/`: 3-camera capture (head + 2 gripper/wrist cams) → audio sync → browser tagger → frame-exact clips → LeRobot v3.0 / v2.1, the h2r_collection flow without HaWoR ([details](collection/README.md)) | working: tested on the h2r_collection Sample session, a rendered capture and four real gripper captures (see [Real captures](#real-captures)) |
| Trajectories in the dataset: `--state-source aruco` reconstructs the gripper TCP from the head clips (14-d h2r_collection layout); with sim ground truth the same dataset also gets `observation.state_gt` / `action_gt` | working in sim and on real captures: gripper value from the gripper (wrist) camera; causal EMA α 0.18 on the predicted pose, position and orientation (chosen by the h2r delta-noise criterion, `sim/ema_sweep.py`); head-camera motion from masked DROID-SLAM with Metric3D scale. Real capture: the mount-based jaw fit needs a calibrated gripper-camera mount and lens, so the gripper value there comes from `scripts/gripper_minmax.py` (jaw-tag image position normalised between the most open and most closed seen; a full open/close at the start of each session will set the range) |
| `sim/render_capture.py`: rendered raw capture (head camera, gripper GoPro, blank second wrist feed, skewed clocks, clap soundtrack) + `sim/check_capture_sync.py` (sync and cut accuracy against ground truth) | working |

## Real captures
All four went through `collection/` with `--state-source aruco --image-size auto` (masked DROID-SLAM for the head).
Raw captures and datasets stay local (`data/`, not in git).

| Capture | Hands | Cameras | Episodes | Result |
|---|---|---|---|---|
| first test, pick and place | right | head + right gripper | 11 (0.9 min) | first real run; the capture in the top preview |
| kitting: "pick the black object and place it inside the box" | right | head + right gripper | 155 (12.1 min) | used for GR00T training in h2r_il |
| **bin picking**: "place the parts from the box into the bin" (2026-11-24, 4 sessions) | **left** | head + left gripper | 12 (19.7 min) | left pose measured from the markers in 99.4 % of frames (median per episode); jaw tags seen by the left gripper camera in 98–100 % of frames; gripper value from `gripper_minmax.py --gripper left --measure separation --group session`. Episodes are long (40–165 s, one box emptied per episode) |
| **two grippers**: "fold the box with both grippers" (2026-11-24) | **both** | head only | 4 (3.8 min) | pose measured in 54–72 % of frames for the right gripper and 70–97 % for the left (the rest held from the last pose); without wrist cameras the gripper value comes from head-camera jaw sightings in only 3–44 % of frames, so it is not usable yet. Preview above |

The two November tests show that each hand works on its own gripper with its own markers (left-hand bin picking) and
that both grippers can be tracked in one head view (box folding). For two-handed data, record both gripper cameras
(`right_w_cam` and `left_w_cam`): the head camera alone sees the jaw tags too rarely.

## Known limitations
- No camera calibration yet: the Osmo Nano intrinsics are the nominal 600 px pinhole (no lens distortion), so real
  poses carry an unmeasured bias, larger near the image edges.
- The gripper-camera mount is nominal; on real captures the gripper value is the min/max-normalised jaw signal
  (`scripts/gripper_minmax.py`), monotonic but not linear in millimetres. Open and close fully at the start of each
  session to set its range.
- A gripper camera that is not rigid on the body (the clip-on DJI cover shifts between and within sessions) smears the
  jaw tags' image paths; use `gripper_minmax.py --measure separation --group session` (distance between the two jaw
  tags, normalised per recording session). Pass `--gripper left` for the left-hand gripper (tags 16/17, `left.gripper`).
- The Osmo Nano head records 4:3 (1920x1440) in some modes; the default `--image-size 1280x720` squashes it. Use
  `--image-size auto` (each camera keeps its aspect at 720 px height).
- The dataset world is the first head-camera frame (as h2r_collection), not gravity-aligned. The gravity frame in
  `dual_preview.py` is for display only; downstream co-training (h2r_il) gravity-aligns each episode itself.
- Two grippers in view: one gripper often hides the other's tags, so poses are held for longer stretches than with
  one gripper (27–45 % of frames for the right gripper in the box-folding test).

## Recording
Cameras are DJI Osmo Nanos, as in h2r_collection (head + one on the gripper). Settings, mounts and the per-session
checklist (4K head, stabilization off, landscape locked, a clap at the start of every take):
[docs/recording_setup_osmo_nano.md](docs/recording_setup_osmo_nano.md).

## Printing the markers
Each gripper has its own sheet of eight markers (DICT_4X4_50): the right-hand gripper
[`assets/print/egoumi_aruco_markers.pdf`](assets/print/egoumi_aruco_markers.pdf) (IDs 0–7), the left-hand gripper
[`assets/print/egoumi_aruco_markers_left.pdf`](assets/print/egoumi_aruco_markers_left.pdf) (IDs 10–17). Each sheet
holds its markers at exact size on one A4 page, with a back page that, printed double-sided, puts each
marker's placement (part, face and which edge is the top) directly behind it. Print at **100 % / Actual size**,
**double-sided, flip on the long edge**, check the 100 mm bar, and cut along the dashed lines without trimming the
white border. Both are generated from `configs/gripper_markers.yaml`:
`python3 scripts/make_marker_sheet.py --gripper right` / `--gripper left` (add `--flip short` if your printer flips
on the short edge).

| Right IDs | Left IDs | Where | Marker | Cut size |
|---|---|---|---|---|
| 0–3 | 10–13 | cube: rear, top, left, right faces | 60 mm | 70 mm (whole face) |
| 4, 5 | 14, 15 | top cover: left and right wings (where the mirrors were) | 35 mm | 45 mm |
| 6, 7 | 16, 17 | finger holders: top pads (right hand: left = thumb, right = index; left hand: mirrored) | 18 mm | 20 mm |

## Both hands
`configs/gripper_markers.yaml` defines two grippers, `right` and `left`: the same body and marker positions, rings
swapped, and separate marker IDs so both can be in view at once. Parts: in the v3 gripper only the two finger holders
differ (`cad/export_left_hand.py` makes the left-hand pair); covers, grip, cube and TPU fingers are shared.

| | right hand | left hand |
|---|---|---|
| marker IDs | 0–7 | 10–17 |
| gripper camera folder | `right_w_cam` | `left_w_cam` |
| dataset slots (14-d h2r layout) | `right.eef.*` (6–11), `right.gripper` (13) | `left.eef.*` (0–5), `left.gripper` (12) |
| per-hand scripts: `gripper_pose.py`, `preview_gripper.py`, `episode_preview.py`, `gripper_minmax.py`, `segment_by_wrist_activity.py`, `make_marker_sheet.py` | `--gripper right` (default) | `--gripper left` |

`convert_to_lerobot.py --grippers` picks which grippers to track (default: all in the layout; `--grippers left` or
`right` for a one-hand dataset, `right,left` for both). An untracked hand's slots stay zero. Sim results for both:
[sim/README.md](sim/README.md#two-grippers-2026-11-23); real ones: [Real captures](#real-captures).

## Quick start: capture → LeRobot dataset
```bash
python3 collection/run_pipeline.py --session <session>   # data/raw/<session>/{top_cam,left_w_cam,right_w_cam}/
```
See [collection/README.md](collection/README.md).

[![LeRobot dataset built from a rendered capture: blank left wrist, head camera, gripper GoPro](assets/dataset_sim_capture.gif)](assets/dataset_sim_capture.mp4)

*A LeRobot v3.0 dataset made by the pipeline from a rendered capture ([mp4](assets/dataset_sim_capture.mp4)): blank
left wrist feed | head camera | GoPro on the gripper. The three recordings started at different times with skewed
clocks; the audio sync recovered the offsets exactly and every cut is frame-exact against ground truth.*

![observation.state (ArUco pipeline) vs observation.state_gt (ground truth) from that dataset](assets/dataset_trajectories.png)

*The same dataset's trajectory columns: `observation.state` reconstructed by the full pipeline (purple) against the
raw `observation.state_gt` (green), right gripper TCP in each episode's first head-camera frame. The gripper pose
comes from the ArUco markers and the head-camera motion from masked DROID-SLAM (Metric3D scale); the
gripper value comes from the wrist camera (within about 1 mm of jaw width). Before the EMA the TCP error is
3.3–5.3 mm median. The pose carries a causal EMA (α 0.18 on position and on orientation, 152 ms lag), which brings
the one-step delta noise to the G1 robot's level; the lag is what separates the purple and green position curves
(`--ema-pos 1` turns it off).*

## Quick start (simulation)
Runs in a Python env with `pyrender`, `trimesh`, `opencv-python` (≥ 4.7, ArUco), `scipy`, `pyyaml` and
`matplotlib` (the HaWoR env from h2r_collection has all of them), with headless EGL rendering and `ffmpeg`.
```bash
sim/run_sim_test.sh pick_place                                            # render -> pose -> preview
MARKERS=configs/gripper_markers_jawflags.yaml sim/run_sim_test.sh pick_place_jawflags
sim/run_sim_test.sh roll --preset roll --seed 1
sim/run_sim_test.sh blur_table --blur 5 -- --cam-source table              # args after -- go to gripper_pose.py
# output: sim/episodes/<name>/preview/{gripper_preview.mp4,metrics.json,timeline.png}
```
Set `PY=/path/to/python` if your interpreter is not the HaWoR conda env. `sim/assets/meshes` is checked in;
`sim/export_meshes.py` regenerates it from the STEP file (needs CadQuery).

## Sim results
Egocentric head camera (behind and above the user's hands) with the h2r_collection DJI Osmo Nano intrinsics at
1080p (600 px focal); gripper and markers as in the CAD. A 4K head (recommended) doubles the marker size in pixels.

| Episode | TCP error median / p90 / max | Jaw width seen by the head camera |
|---|---|---|
| pick-and-place | 2.7 / 6.1 / 15.0 mm | 10 % of frames (width error median 0.20, max 0.66 mm) |
| wrist roll | 1.6 / 2.6 / 5.1 mm | 8 % (median 0.23, max 0.48 mm) |

Jaw width comes from the **gripper (wrist) camera**, as in UMI. In the render it sits at the GoPro lens, pitched
down 15° so both jaw tags stay in its pinhole frame over the full travel; it sees both tags at every travel.

What the sim showed so far (details in [sim/README.md](sim/README.md)):
- From the head camera the GoPro and the cube often block the holder-top jaw tags; the wrist camera always sees
  them. An earlier claim here, that they were never visible, came from two renderer bugs (sheared jaw-tag
  textures; stickers lit only by ambient light), both fixed.
- Frames where only one body tag is visible cause most of the head-camera pose error: the TCP is about 29 cm from
  the cube tags.
- Head-camera motion comes from masked DROID-SLAM with Metric3D scale, with the
  gripper and hand masked at their ArUco pose. On the rendered capture it tracks the head within 2–4 mm and
  0.03–0.05° (median); Metric3D's scale is 8–22 % off, the largest remaining term. In a plain-coloured room it
  failed (scale 3.9× off, 13 mm/frame jitter): it needs scene texture, which real rooms have.
- There is no table marker: like h2r_collection, the world frame is each episode's first head-camera frame.

Not modelled yet: lens distortion, rolling shutter, glare. The TCP point is an estimate from the CAD.

## Layout
```
cad/            CadQuery build scripts (v1 → v3), Stanford UMI input STEP, v3 print files, renders
collection/     capture → LeRobot pipeline (sync, tagger, converter)
configs/        marker layouts (body frame = CAD assembly frame, metres), sim camera
docs/           pipeline plan for h2r_collection, print notes
sim/            episode + raw-capture renderers, sync/cut checker, mesh export, one-command test runner
umi_pipe/       shared model / rendering / pose-estimation code
scripts/        gripper_pose.py (pipeline), preview_gripper.py / episode_preview.py (one gripper), dual_preview.py +
                export_viewer.py (both grippers), gripper_minmax.py, segment_by_wrist_activity.py, make_marker_sheet.py
viewer/         browser 3D viewer for export_viewer.py output
assets/         README media
```

## Credits and licence
- The gripper design is adapted from Stanford's [Universal Manipulation Interface (UMI)](https://umi-gripper.github.io/)
  (Chi et al., RSS 2024): its CAD, mechanism and soft fingers are kept, the trigger is replaced by a thumb + index
  pinch, and the side mirrors are removed to make room for ArUco markers. The files in `cad/input/` are their
  design exported from Onshape; their terms apply to that design.
- Data pipeline: [h2r_collection](https://github.com/ravikola02/h2r_collection); `collection/` vendors its sync,
  tagger and dataset writers.
- Head-camera SLAM: the masked DROID-SLAM + Metric3D-scale approach comes from
  [HaWoR](https://github.com/ThunderVVV/HaWoR) (CC BY-NC-ND), and `collection/head_slam.py` runs HaWoR's own SLAM
  wrapper (`hawor_slam`, unmodified) from a local HaWoR checkout; HaWoR is not redistributed here.
  [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) (BSD-3), [Metric3D](https://github.com/YvanYin/Metric3D) (BSD-2).
- The code in this repository is MIT licensed (see `LICENSE`).
