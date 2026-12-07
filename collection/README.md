# collection/: 3-camera capture → LeRobot dataset

> Tested on the [h2r_collection](https://github.com/ravikola02/h2r_collection) Sample session, a rendered capture and
> a real gripper capture (head + gripper camera). The gripper trajectory comes from `--state-source aruco` (head-camera
> motion from masked DROID-SLAM); without it, datasets are video-only (or carry a flagged zero placeholder). On real
> captures, set the gripper value with `scripts/gripper_minmax.py` until the gripper camera is calibrated.

The same flow as h2r_collection's pipeline, with HaWoR removed:

1. **Sync:** cameras aligned by creation time and refined by audio cross-correlation (`sync_videos.py`).
2. **Tag + cut:** a local web tagger to mark episodes; **Save + Cut** writes the cut sheet and frame-exact clips (`episode_tagger.py`).
3. **Convert:** clips → LeRobot v3.0 (default) or v2.1 (`convert_to_lerobot.py`).

```bash
# one command: tag in the browser, then convert
python3 collection/run_pipeline.py --session <session>

# several captures into one dataset (additive cut sheet)
python3 collection/run_pipeline.py --session A --session B --collection combo

# re-convert existing clips only; LeRobot 2.1 instead of 3.0; 14-d zero placeholder state
python3 collection/run_pipeline.py --session <session> --skip-tag --overwrite --dataset-version v21 --state-source zeros

# review the cuts before converting
python3 collection/preview_clips.py --session <session>
```
Needs Python ≥ 3.9 with `numpy`, `pandas` and `pyarrow`, plus a non-snap `ffmpeg`/`ffprobe` (the scripts put
`/usr/bin` first on `PATH`: the snap build cannot read external drives and silently breaks the audio sync).

## Cameras
Recording settings and per-session checklist: [docs/recording_setup_osmo_nano.md](../docs/recording_setup_osmo_nano.md).

The same setup as h2r_collection: **DJI Osmo Nano** (OW001) on the head and as the wrist cameras. The gripper camera
is the right wrist feed, on the gripper's camera mount; the left wrist feed may be blank. Intrinsics are the ones
h2r_collection used, in `configs/cameras_osmo_nano.yaml` (the default `--camera` for `--state-source aruco`):

| | h2r recording modes | intrinsics |
|---|---|---|
| head | 1920×1080 @ 59.94 fps, or 3840×2160 10-bit @ 59.94 / 47.95 | HaWoR focal 600 px at 1920 wide (1200 px at 3840), principal point at the image centre, no distortion model |
| wrist / gripper camera | 1920×1080 @ 29.97 fps | the same lens; gripper camera mount: nominal, at the GoPro-mount lens position, pitched 15° down |

- Intrinsics are rescaled to each clip's resolution, and every dataset row takes the frame nearest its timestamp
  from each camera's own rate, so a 59.94 fps head and 29.97 fps wrists line up on the 30 fps rows.
- `--fps auto` uses the slowest camera, rounded to an integer (30 here), the rate h2r_collection resampled to.
- **Unverified:** lens distortion. The Osmo Nano is a 12 mm-equivalent wide lens; HaWoR never modelled distortion,
  so markers near the image edge will be biased until a calibration replaces these numbers. The gripper-camera
  mount is nominal too: the Osmo Nano's lens is not where the GoPro dummy's is.

## Head-camera motion (SLAM)
`--state-source aruco` places the gripper in each episode's first head-camera frame, so it needs the head camera's
motion. `--cam-motion droid_slam` (the default) runs masked DROID-SLAM with Metric3D metric scale, the same SLAM as
h2r_collection. The approach comes from HaWoR, and `collection/head_slam.py` runs HaWoR's SLAM wrapper (`hawor_slam`,
unchanged) in the HaWoR env. (`hawor_slam` is still accepted as the old name of the flag value.) Per
episode it writes the head frames at the dataset-row timestamps, masks the gripper CAD and a hand/forearm stand-in at
each row's ArUco pose (dilated 25 px; the markers are the strongest features in view, so SLAM must not track
them), runs SLAM, and caches one camera pose per row under `<out>/../slam_cache/`.

Needs a h2r_collection checkout with HaWoR and its weights (`HAWOR_REPO`, default `../h2r_collection/HaWoR` next
to this repo), the HaWoR conda env (`HAWOR_PYTHON`, default `~/anaconda3/envs/hawor/bin/python`) and a GPU. About
25–35 s per 6 s episode here. DROID-SLAM is BSD-3 and Metric3D BSD-2; HaWoR's wrapper is CC BY-NC-ND, used
unmodified and not vendored.

Results on the rendered capture (Osmo Nano intrinsics, textured room; `sim/check_slam.py`):

| episode | head camera vs truth, median / max | rotation, median / max | Metric3D scale off by | TCP vs truth, median / p90 (SLAM + ArUco, before EMA) |
|---|---|---|---|---|
| pick-and-place | 4.0 / 7.3 mm | 0.03 / 0.08° | 15 % | 5.3 / 9.3 mm |
| wrist roll | 4.0 / 8.1 mm | 0.05 / 0.11° | 22 % | 4.3 / 7.4 mm |
| put back | 1.9 / 4.0 mm | 0.03 / 0.07° | 8 % | 3.3 / 8.3 mm |

- With the true head motion instead, the TCP error is 1.3–2.9 mm median: SLAM adds about 2–3 mm, mostly through
  Metric3D's scale.
- **Mask:** without it the head-camera error grows to 4.1–5.7 mm median and up to 23.5 mm, the worst rotation to
  0.52°, and the TCP median to 4.8–5.9 mm. The gripper covers ~4 % of the sim frame; a real hand and forearm cover
  more, so the mask matters more on real footage.
- **Texture:** in the earlier plain-coloured sim room SLAM failed (Metric3D scale 3.9× off, 13 mm per-frame jitter,
  TCP 37 mm median). Real rooms have texture; a bare white workspace would not.

## Two-gripper preview and web viewer
After a `--state-source aruco --grippers right,left` build (SLAM cache present):
```bash
PYOPENGL_PLATFORM=egl ~/anaconda3/envs/hawor/bin/python scripts/dual_preview.py --collection data/output/<c> --episode ep001
~/anaconda3/envs/hawor/bin/python scripts/export_viewer.py --collection data/output/<c>      # every episode with a scene
python3 -m http.server 8771 --bind 127.0.0.1 --directory data/output/<c>/viewer               # open http://127.0.0.1:8771/
```
- `dual_preview.py` renders both grippers in one scene (recording + mesh overlay | front view | ego view) and writes
  `preview/<ep>/preview_dual/{dual_preview.mp4,scene.npz,gravity.json}`; `--scene-only` skips the video.
- **World frame (display only; the dataset keeps the first head-camera frame):** z = gravity up from the table plane
  (Metric3D depth on 12 head frames, RANSAC, rotated into the SLAM world), origin on the table under the first head
  pose, y = the operator's left from the right-to-left gripper chord (with one gripper: head -> TCP).
- **Metric3D depth is rescaled to the ArUco tags** before the table height is used: on the 2026-11-24 dual-arm sample
  it read 1.32x short (IQR 1.23-1.52) with the f = 600 px intrinsics. The SLAM translations are NOT rescaled: the
  world gripper tracks are steadiest unscaled (frame-to-frame jump median 5.4 mm vs 5.8 / 7.6 mm at x1.32 / x2).
- The world view uses the converter's causal EMA (0.18, SO(3) for rotation) per tracked run; the overlay stays raw.
  Gaps longer than 5 rows hide that gripper instead of holding it. Jaws are drawn open (gripper value not shown).
- `viewer/index.html` (three.js 0.160 from jsDelivr): video and 3D scene synced on `video.currentTime`; front / top /
  follow-head views, whole-track toggle, speed, space and arrow-key stepping. The video is fetched as a blob, so seeking
  works with Python's `http.server` (no range requests). Local only: the footage stays on this machine.

## Data layout
Everything lives under the data root, `<repo>/data` by default or `--data-root` / `EGOUMI_DATA_ROOT`
(for example an external SSD).
```
data/raw/<session>/
├── top_cam/      <one>.MP4    # head (egocentric, required)
├── left_w_cam/   <one>.MP4    # wrist_left  (left gripper camera, optional)
└── right_w_cam/  <one>.MP4    # wrist_right (right gripper camera, optional)

data/output/<collection>/
├── clips.json                 # cut sheet (source of truth; a bare single session keeps data/raw/<s>/clips.json)
├── episode_clips/{ep}_{head,wrist_left,wrist_right}.mp4
└── lerobot_v3/ (or lerobot_v2/)
```
Camera keys: `observation.images.{head,wrist_left,wrist_right}` (identical to h2r_collection).

## Dataset contents
| `--state-source` | `observation.state` / `action` | use |
|---|---|---|
| `none` (default) | absent: video-only dataset | viewing, visual pre-training, checking cuts and sync |
| `zeros` | 14-d zeros in the h2r_collection layout (`left/right.eef.{x,y,z,roll,pitch,yaw}`, `left/right.gripper`), `info.json → egoumi.state_placeholder: true` | smoke-testing training code only; **never train on it** |
| `aruco` | the TCP pose of each tracked gripper (`--grippers`, default all in the marker layout: `right` → `right.*`, `left` → `left.*`) reconstructed from the **head clips** with the ArUco pipeline (`umi_pipe.pose`); each `<hand>.gripper` from that gripper's jaw tags seen by its **gripper (wrist) camera** (`right_w_cam` / `left_w_cam`; head-camera jaw sightings as a fallback), interpolated across frames without one; an untracked hand stays zero. Causal EMA α 0.18 on position (`--ema-pos`) and on orientation (`--ema-rot`, filtered on SO(3) so the ±π wrap cannot break it; defaults to the position α so the whole pose has one lag), and on the gripper (`--ema-grip`, also defaults to the position α, so state and gripper carry one lag); see below for how α was chosen. Head-camera motion: `--cam-motion droid_slam` (default; masked DROID-SLAM + Metric3D, see *Head-camera motion* below), `sim_gt` (sim ground truth) or `none`. With `--sim-gt` the same dataset also gets **`observation.state_gt` / `action_gt`**, the ground truth in the same frame and layout | tested in sim against ground truth and on a real capture |
| `sim_gt` | the sim ground truth only (`sim/render_capture.py` sessions) | testing the trajectory plumbing |

- Episode length = the shortest camera clip at `--fps` (floor), so every camera has exactly one frame per row.
- `--image-size`: `WxH` for every camera (default 1280x720), `auto` = each camera's own aspect ratio at 720 px height
  (`auto:H` for another height; a 4:3 head becomes 960x720 instead of being squashed), or `head=WxH,wrist_left=WxH`.
- `--fps auto` (default) keeps the cameras' own rate instead of resampling (h2r_collection forced 30 for HaWoR).
- v2.1 output also writes `meta/episodes_stats.jsonl`, so LeRobot's own v2.1 → v3.0 converter accepts it unchanged.
- `meta/egoumi_episodes.json` maps dataset episode indices to cut-sheet names and per-camera frame counts, plus the
  state source's per-episode report (pose coverage, single-tag share, gripper coverage, error vs ground truth).
- Trajectory convention (as in h2r_collection): world = the episode's first head-camera frame, OpenCV optical axes,
  metres; eef frame = h2r_collection's hand frame on the gripper: +z approach (body +Y, finger direction), +y jaw
  axis toward the thumb-side jaw (body -X), +x grip-plane normal (body -Z); rpy = intrinsic XYZ, wrapped; gripper 1 = closed;
  `action[t] = state[t+1]`.

## Dummy capture for testing (pyrender)
`sim/render_capture.py` renders a raw session in this layout: head camera + right gripper camera (a GoPro on the
gripper looking along the fingers, 120° pinhole) + a **blank** left wrist feed (black frames, audio only). The three
recordings start at different times, carry deliberately skewed `creation_time` clocks, and share a room
soundtrack with claps, so the audio sync has to do real work. Ground truth goes to `<session>/sim_gt/`.
```bash
PYOPENGL_PLATFORM=egl ~/anaconda3/envs/hawor/bin/python sim/render_capture.py --out data/raw/sim_capture
python3 collection/sync_videos.py --session sim_capture --config data/raw/sim_capture/sim_gt/clips_gt.json \
    --output sim_capture/episode_clips                           # or tag it by hand with run_pipeline.py
python3 collection/convert_to_lerobot.py --cut-sheet data/raw/sim_capture/sim_gt/clips_gt.json \
    --clips-dir data/output/sim_capture/episode_clips --out data/output/sim_capture/lerobot_v3
python3 sim/check_capture_sync.py --session data/raw/sim_capture --clips data/output/sim_capture/episode_clips
```
The left feed's blank recording is deliberate: it stands in for the other hand's wrist camera when only one
gripper is used.

## Provenance
`sync_videos.py`, `episode_tagger.py`, `episodes.py`, `video_io.py`, `lerobot_v30.py` and `preview_clips.py` are
vendored from h2r_collection at commit `0783627` (MIT, same author). Changes are marked `egoumi change`: a
data-root override, and optional state/action in the writers. `lerobot_v21.py` is the generic part of
h2r_collection's converter. `convert_to_lerobot.py`, `state_sources.py` and `run_pipeline.py` are new.

## Verified (2026-10-28, h2r_collection Sample session: 3 cameras, 25 fps, 3 test episodes)
- Cut → convert for all four combinations (v3.0 / v2.1 × `none` / `zeros`): 277 frames, all cameras equal to the
  parquet row count.
- v3.0 loads in LeRobot 0.4.1 (`LeRobotDataset`): episode boundaries, tasks and all three 720p streams decode.
- v2.1 converts with LeRobot's upstream `convert_dataset_v21_to_v30` and then loads.
- The tagger starts, finds the session (head_wrist, overlap 4.93–17.48 s) and serves its UI. Tagging itself is a
  manual browser step and was not exercised here.

## Verified on the pyrender dummy capture (2026-10-28: 3 episodes, head + gripper GoPro + blank left feed)
- Audio sync recovered both offsets exactly (+0.817 s, −0.433 s; confidence 800–920). The MP4 container keeps
  `creation_time` to whole seconds only, so metadata alone was off by 183 ms and 1,567 ms: the claps matter.
- Every clip matches the raw recording frame-exactly at both ends (`sim/check_capture_sync.py`); the blank feed
  stays blank; 525 frames load in LeRobot 0.4.1 with both the PyAV and torchcodec backends.
- Trajectory test with the TRUE head motion (`run_pipeline.py --skip-tag --state-source aruco --sim-gt ... --camera ... --cam-motion sim_gt`; egocentric head
  camera, gripper camera pitched 15° down): one dataset with both `observation.state` (predicted) and
  `observation.state_gt` (raw ground truth). Pose on 100 % of frames; gripper from the wrist camera on 100 %, within
  1.1 mm of jaw width. Before the EMA, with the h2r Osmo Nano intrinsics at 1080p (600 px): TCP error median
  2.8 / 1.3 / 2.9 mm, p90 7.1 / 2.6 / 7.7 mm (pick-and-place / wrist roll / put back), single-tag stretches in the
  head view (41 / 5 / 38 % of frames) reaching 23–31 mm. (With the earlier 1050 px sim camera: median
  1.5 / 0.56 / 2.4 mm.) Sync exact, every cut frame-exact. `state_gt` matches the independent `sim_gt` build
  exactly; `action` / `action_gt` are the next state within every episode.
- **Choosing the EMA** (`sim/ema_sweep.py`, same criterion as the h2r datasets): the least smoothing whose one-step
  delta noise, which is what the actions see, reaches the G1 encoder-FK level (0.30 / 0.26 / 0.27 mm per-frame floor ->
  0.68 mm per step over 3 axes). The raw ArUco deltas are 4.2 mm.

  | position α | lag | delta noise | error vs raw GT, median |
  |---|---|---|---|
  | 1.0 (off) | 0 ms | 4.20 mm | 1.2 mm |
  | 0.3 | 78 ms | 1.08 mm | 9.0 mm |
  | 0.2 | 133 ms | 0.72 mm | 14.9 mm |
  | **0.18 (default)** | **152 ms** | **0.65 mm** | **16.5 mm** |
  | 0.164 (h2r kitting) | 170 ms | 0.59 mm | 18.4 mm |

  Orientation uses the same α (one lag for the whole pose), filtered on SO(3):

  | orientation α | lag | 1-step delta noise | noise vs equally filtered GT, median / max | error vs raw GT, median |
  |---|---|---|---|---|
  | 1.0 (off) | 0 ms | 0.76° | 0.21 / 4.0° | 0.21° |
  | 0.3 | 78 ms | 0.19° | 0.15 / 2.1° | 1.5° |
  | **0.18 (default)** | **152 ms** | **0.11°** | **0.15 / 1.6°** | **2.9°** |

  The EMA does little for the per-frame error itself: that is slow bias from single-tag stretches, not jitter. The
  gripper gets the same α (0.18) by default so the whole state carries one lag. In sim the wrist-camera width is
  already clean (median error 0.00 mm) and the EMA only adds lag there (α 0.3: p90 error 0.87 -> 4.2 mm); on the
  real capture the min/max-normalised signal steps by up to ~0.1 per frame, which the EMA smooths. `--ema-grip 1.0`
  turns it off. These are sim numbers; re-run the sweep once real captures have ground truth.
- **Cutter fix** (`sync_videos.clip_camera`, marked `egoumi change`): for a camera whose start offset is not a whole
  number of frames, clip frame 0 used to duplicate frame 1 (one frame dropped at every cut). It now seeks on the
  camera's own frame grid and caps at `-frames:v` with passthrough timestamps. h2r_collection still has the old code.
