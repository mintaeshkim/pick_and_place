"""Export a short grasp recording after the hardware has disconnected."""

import cv2
import numpy as np

from task.observations import resize_rgb


def save_diagnosis(output, samples):
    """Video frame i and native RGB pair i both belong to the same steps.jsonl row."""
    rows, wrist, external = zip(*samples, strict=True)
    archive = output / "frames.partial.npz"
    np.savez_compressed(
        archive,
        step=[row["step"] for row in rows],
        wrist=np.stack(wrist),
        external=np.stack(external),
    )
    archive.replace(output / "frames.npz")  # Keep the originals even if the video codec fails.

    path = output / "diagnose.partial.mp4"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 416))
    try:
        if not video.isOpened():
            raise OSError("could not open the MP4 encoder; native images are in frames.npz")
        start = rows[0]["scheduled_ns"]
        for row, wrist_rgb, external_rgb in samples:
            canvas = np.full((416, 960, 3), 24, np.uint8)
            # Enlarge the exact 160x90 RGB crop the actor uses, without smoothing it.
            for x, view, rgb in ((0, "wrist", wrist_rgb), (480, "external", external_rgb)):
                actor_rgb = resize_rgb(rgb).transpose(1, 2, 0)
                bgr = cv2.cvtColor(actor_rgb, cv2.COLOR_RGB2BGR)
                canvas[34:304, x : x + 480] = cv2.resize(
                    bgr, (480, 270), interpolation=cv2.INTER_NEAREST
                )
                frame = row["frames"][view]
                _label(
                    canvas,
                    x + 12,
                    24,
                    f"{view}  #{frame['number']}  ({frame['age_at_command_ms']:.0f} ms old)",
                )

            t = (row["read_start_ns"] - start) / 1e9
            measured, sent = row["measured"], row.get("sent")
            opening = f"{sent[5]:.1f}" if sent is not None else "not confirmed"
            _label(
                canvas,
                12,
                330,
                f"step {row['step']:02d}   t={t:.3f}s   |   gripper (0=closed): read {measured[5]:.1f}   sent {opening}",
            )
            _label(
                canvas,
                12,
                357,
                "Arm degrees:   shoulder pan / shoulder lift / elbow / wrist flex / wrist roll",
            )
            _label(canvas, 12, 383, "Read before send:  " + _angles(measured))
            _label(
                canvas,
                12,
                408,
                "Sent this tick:    " + (_angles(sent) if sent is not None else "not confirmed"),
            )
            video.write(canvas)
    finally:
        video.release()
    check = cv2.VideoCapture(str(path))
    try:
        if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != len(rows) or not check.read()[0]:
            raise OSError("diagnostic MP4 failed verification; native images are in frames.npz")
    finally:
        check.release()
    path.replace(output / "diagnose.mp4")
    print(f"Saved {len(rows)} paired policy frames: {output / 'diagnose.mp4'}")


def _angles(joints):
    return "  /  ".join(f"{v:6.1f}" for v in joints[:5])


def _label(canvas, x, y, text):
    cv2.putText(
        canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (240, 240, 240), 1, cv2.LINE_AA
    )
