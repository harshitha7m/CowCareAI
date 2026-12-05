"""Video analysis: cow detection + tracking + per-cow behaviour, annotated H.264 output.

Efficiency choices
  * models are loaded once (registry); a fresh YOLO instance per video only resets tracker state
  * detection/behaviour run on frames sampled at VIDEO_SAMPLE_FPS (default 5 fps); every
    original frame is still written to the output, with the latest boxes held in between,
    so the annotated video keeps the source frame rate and timestamps
  * all crops of a frame are embedded in one batch
  * frames are piped straight into ffmpeg (libx264, yuv420p, +faststart) -> playable in
    browsers, original audio track copied when present; no intermediate files
"""
import csv
import json
import logging
import shutil
import subprocess
import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

from backend import config
from backend.models.behavior import crop_boxes
from backend.services.model_registry import registry

log = logging.getLogger("cowcare.video")

COLORS = {"Standing": (80, 175, 76), "Lying_Down": (243, 150, 33), "Foraging": (0, 152, 255),
          "Drinking_Water": (212, 188, 0), "Rumination": (176, 39, 156), "cow": (200, 200, 200)}


def ffprobe(path):
    if not shutil.which("ffprobe"):
        return {}
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, timeout=60)
    if r.returncode != 0:
        return {}
    j = json.loads(r.stdout or b"{}")
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), None)
    return dict(video_codec=v.get("codec_name"), has_audio=a is not None,
                audio_codec=a.get("codec_name") if a else None,
                audio_sample_rate=int(a["sample_rate"]) if a and a.get("sample_rate") else None,
                container_duration_s=float(j.get("format", {}).get("duration", 0) or 0))


class Writer:
    """ffmpeg pipe writer (H.264) with an OpenCV fallback."""

    def __init__(self, out_path, w, h, fps, src_path):
        self.out_path, self.proc, self.cv = out_path, None, None
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps:.6f}", "-i", "-", "-i", str(src_path), "-map", "0:v:0", "-map", "1:a:0?",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", str(out_path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            self.encoder = "ffmpeg-libx264"
        else:
            self.cv = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            self.encoder = "opencv-mp4v (may not play in all browsers; install FFmpeg)"

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode(errors="ignore")
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg encoding failed: {err[:400]}")
        else:
            self.cv.release()


SHORT = {"Standing": "Standing", "Lying_Down": "Lying", "Foraging": "Foraging", "Drinking_Water": "Drinking",
         "Rumination": "Ruminating"}


def draw(frame, dets, scale, t):
    for d in dets:
        x1, y1, x2, y2 = (int(v * scale) for v in d["box"])
        lab = d.get("behavior") or "cow"
        col = COLORS.get(lab, COLORS["cow"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        who = f"Cow {d['track_id']}" if d.get("track_id") is not None else "Cow"
        txt = f"{who} | {SHORT.get(lab, lab)} {d['behavior_conf']:.0%}" if d.get("behavior") else f"{who} {d['conf']:.0%}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(frame, txt, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    stamp = f"t={t:6.2f}s  cows={len(dets)}"
    cv2.rectangle(frame, (0, 0), (230, 26), (0, 0, 0), -1)
    cv2.putText(frame, stamp, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def cow_class_id(model):
    """COCO models: 19 ("cow"); the CBVD fine-tuned single-class model: 0 (ultralytics names it "item")."""
    if len(model.names) == 1:
        return int(next(iter(model.names)))
    return next((int(k) for k, v in model.names.items() if v == "cow"), config.YOLO_COW_CLASS)


def analyze_video(path, out_dir, progress=lambda f, s: None):
    t_start = time.time()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not open the video file")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w == 0 or h == 0:
        raise ValueError("video has no readable frames")
    stride = max(1, int(round(fps / config.VIDEO_SAMPLE_FPS)))
    scale = min(1.0, config.VIDEO_MAX_OUTPUT_WIDTH / w)
    ow, oh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    info = dict(fps=round(fps, 3), frames=n_frames, width=w, height=h, duration_s=round(n_frames / fps, 3),
                sample_every_n_frames=stride, analysed_fps=round(fps / stride, 3),
                behavior_fps=round(fps / stride / max(1, int(round(config.VIDEO_SAMPLE_FPS / max(config.VIDEO_BEHAVIOR_FPS, 0.1)))), 3),
                output_resolution=f"{ow}x{oh}", **ffprobe(path))

    detector = registry.new_detector()
    if detector is None:
        raise RuntimeError(f"cow detector weights missing: {config.YOLO_WEIGHTS}")
    cow_cls = cow_class_id(detector)
    heads = registry.behavior_heads()
    embedder = registry.crop_embedder() if heads else None
    classes = list(heads["primary"].classes_) if heads else []
    beh_every = max(1, int(round(config.VIDEO_SAMPLE_FPS / max(config.VIDEO_BEHAVIOR_FPS, 0.1))))
    smooth_n = max(1, int(round(2.0 * fps / stride / beh_every)))  # ~2 s of behaviour samples per track
    last_label = {}
    sample_i = 0
    track_hist = defaultdict(lambda: deque(maxlen=smooth_n))

    out_video = out_dir / "annotated.mp4"
    writer = Writer(out_video, ow, oh, fps, path)
    det_csv = open(out_dir / "detections.csv", "w", newline="")
    cw = csv.writer(det_csv)
    cw.writerow(["frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "det_conf", "behavior", "behavior_conf",
                 "posture", "activity"] + [f"p_{c}" for c in classes])
    counts_timeline, behavior_timeline = [], []
    track_obs = defaultdict(list)
    last = []
    det_time = beh_time = 0.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            if idx % stride == 0:
                t0 = time.time()
                r = detector.track(frame, persist=True, tracker="bytetrack.yaml", classes=[cow_cls],
                                   conf=config.DETECT_CONF, imgsz=config.DETECT_IMGSZ, verbose=False, device="cpu")[0]
                det_time += time.time() - t0
                b = r.boxes
                xyxy = b.xyxy.numpy() if len(b) else np.zeros((0, 4))
                confs = b.conf.numpy() if len(b) else np.zeros(0)
                ids = b.id.numpy().astype(int) if (len(b) and b.id is not None) else [None] * len(xyxy)
                dets = [dict(box=xyxy[i].tolist(), conf=float(confs[i]), track_id=None if ids[i] is None else int(ids[i]))
                        for i in range(len(xyxy))]
                # behaviour every `beh_every` samples, or immediately when a track has no label yet
                run_beh = sample_i % beh_every == 0 or any(d["track_id"] not in last_label for d in dets)
                sample_i += 1
                if heads and len(dets) and not run_beh:  # reuse each track's latest smoothed label
                    for d in dets:
                        if d["track_id"] in last_label:
                            d.update(last_label[d["track_id"]])
                if heads and len(dets) and run_beh:
                    t1 = time.time()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    emb = embedder(crop_boxes(rgb, xyxy)).astype(np.float32)
                    P = heads["primary"].predict_proba(emb)
                    post = heads["posture"].predict(emb)
                    act = heads["activity"].predict(emb)
                    beh_time += time.time() - t1
                    for i, d in enumerate(dets):
                        key = d["track_id"] if d["track_id"] is not None else f"u{idx}_{i}"
                        track_hist[key].append(P[i])
                        sm = np.mean(track_hist[key], axis=0)  # temporal smoothing per track
                        k = int(np.argmax(sm))
                        d.update(behavior=classes[k], behavior_conf=float(sm[k]), posture=str(post[i]),
                                 activity=str(act[i]), probs=sm.tolist())
                        if d["track_id"] is not None:
                            last_label[d["track_id"]] = {k2: d[k2] for k2 in
                                                         ("behavior", "behavior_conf", "posture", "activity", "probs")}
                for d in dets:
                    cw.writerow([idx, round(t, 3), d["track_id"], *[round(v, 1) for v in d["box"]], round(d["conf"], 4),
                                 d.get("behavior"), round(d.get("behavior_conf", 0), 4), d.get("posture"),
                                 d.get("activity")] + [round(p, 4) for p in d.get("probs", [])])
                    if d["track_id"] is not None:
                        track_obs[d["track_id"]].append((t, d.get("behavior"), d["conf"]))
                counts_timeline.append(dict(time_s=round(t, 2), cows=len(dets)))
                behavior_timeline.append(dict(time_s=round(t, 2), **Counter(d.get("behavior") or "unknown" for d in dets)))
                last = dets
                if n_frames:
                    progress(min(0.97, idx / n_frames), f"frame {idx}/{n_frames}")
            out = frame if scale == 1.0 else cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_LINEAR)  # display only
            draw(out, last, scale, t)
            writer.write(out)
            idx += 1
    finally:
        cap.release()
        det_csv.close()
        writer.close()
    if idx == 0:
        raise ValueError("no frames could be decoded")

    beh_counts = Counter()
    for row in behavior_timeline:
        for k, v in row.items():
            if k != "time_s":
                beh_counts[k] += v
    total_obs = sum(beh_counts.values())
    tracks = []
    for tid, obs in sorted(track_obs.items()):
        bc = Counter(o[1] for o in obs if o[1])
        tracks.append(dict(track_id=tid, first_s=round(obs[0][0], 2), last_s=round(obs[-1][0], 2), observations=len(obs),
                           dominant_behavior=bc.most_common(1)[0][0] if bc else None,
                           behavior_fractions={k: round(v / len(obs), 3) for k, v in bc.items()},
                           mean_det_conf=round(float(np.mean([o[2] for o in obs])), 3)))
    elapsed = time.time() - t_start
    cows = [c["cows"] for c in counts_timeline]
    progress(1.0, "video done")
    return dict(
        status="completed", video_info=info, annotated_video="annotated.mp4", detections_csv="detections.csv",
        encoder=writer.encoder,
        detection=dict(model=config.YOLO_WEIGHTS.name, cow_class_id=cow_cls, imgsz=config.DETECT_IMGSZ,
                       conf_threshold=config.DETECT_CONF,
                       frames_analysed=len(counts_timeline), mean_cows_per_frame=round(float(np.mean(cows)), 2) if cows else 0,
                       max_cows_in_frame=int(max(cows)) if cows else 0, unique_tracks=len(track_obs),
                       mean_detection_conf=round(float(np.mean([o[2] for v in track_obs.values() for o in v])), 3)
                       if track_obs else None),
        behavior=dict(available=heads is not None, classes=classes,
                      model_version=heads["meta"]["version"] if heads else None,
                      observation_counts=dict(beh_counts),
                      observation_fractions={k: round(v / total_obs, 4) for k, v in beh_counts.items()} if total_obs else {},
                      smoothing=f"mean of per-frame probabilities over the last {smooth_n} behaviour samples (~2 s) per track; "
                                f"behaviour evaluated every {beh_every} detector sample(s)",
                      note="Single-frame appearance model; rumination and drinking are temporal behaviours and are "
                           "the least reliable classes (see model metrics)."),
        counts_timeline=counts_timeline, behavior_timeline=behavior_timeline, tracks=tracks,
        timing=dict(total_s=round(elapsed, 2), detection_s=round(det_time, 2), behavior_s=round(beh_time, 2),
                    realtime_factor=round((idx / fps) / elapsed, 3) if elapsed else None),
    )
