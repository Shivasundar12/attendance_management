import cv2
import numpy as np
import io

def _read_jpg_bytes(b):
    arr = np.frombuffer(b, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return img

def check_liveness_from_images(frames, motion_threshold=2.5):
    """
    frames: list of bytes (JPEG/PNG) or numpy arrays. Returns dict:
      {"moving": bool, "score": float}

    The function computes dense optical flow (Farneback) between the first
    and last frame (or successive frames) and derives a motion score.
    If the score exceeds motion_threshold the face is considered moving.
    """
    imgs = []
    for f in frames:
        if isinstance(f, (bytes, bytearray)):
            img = _read_jpg_bytes(f)
        elif hasattr(f, 'read'):
            img = _read_jpg_bytes(f.read())
        else:
            # assume numpy array
            img = f
        if img is None:
            continue
        imgs.append(img)

    if len(imgs) < 2:
        return {"moving": False, "score": 0.0, "reason": "need_at_least_two_frames"}

    # compute motion between consecutive frames and average magnitude
    mags = []
    for i in range(1, len(imgs)):
        prev = imgs[i-1]
        cur = imgs[i]
        # ensure same size
        if prev.shape != cur.shape:
            cur = cv2.resize(cur, (prev.shape[1], prev.shape[0]))
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None,
                                            pyr_scale=0.5, levels=3, winsize=15,
                                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
        # take median of magnitudes to be robust to noise
        mags.append(float(np.median(mag)))

    score = float(np.mean(mags))
    moving = score >= motion_threshold
    return {"moving": bool(moving), "score": score}
