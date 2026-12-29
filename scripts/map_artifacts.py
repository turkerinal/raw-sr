import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
FRAME = 6


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def checker_response(plane):
    return 0.25 * (plane[:-1, :-1] - plane[:-1, 1:] - plane[1:, :-1] + plane[1:, 1:])


def artifacts(image, guide=None):
    image = np.asarray(image, dtype=np.float32)
    luma = image @ LUMA
    chroma = np.stack([image[..., 0] - image[..., 1], image[..., 2] - image[..., 1]], axis=-1)
    guide = luma if guide is None else np.asarray(guide, dtype=np.float32) @ LUMA
    smooth = cv2.GaussianBlur(guide, (0, 0), 1.5)
    slope = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125),
                     cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125))
    inside = np.zeros(luma.shape, dtype=bool)
    inside[2*FRAME:-2*FRAME, 2*FRAME:-2*FRAME] = True
    flat = inside & (slope <= np.quantile(slope[inside], 0.25))
    edge = inside & (slope >= np.quantile(slope[inside], 0.95))
    detail = chroma - cv2.GaussianBlur(chroma, (0, 0), 1.5)
    checker = np.stack([checker_response(plane) for plane in (luma, chroma[..., 0], chroma[..., 1])], axis=-1)
    outer = np.ones(checker.shape[:2], dtype=bool)
    outer[FRAME:-FRAME, FRAME:-FRAME] = False
    core = inside[:-1, :-1]
    return {
        "chroma_noise": rms(detail[flat]),
        "luma_noise": rms((luma - cv2.GaussianBlur(luma, (0, 0), 1.5))[flat]),
        "luma_checker": rms(checker[core][:, 0]),
        "chroma_checker": rms(checker[core][:, 1:]),
        "border_checker": rms(checker[outer]),
        "edge_chroma": rms(detail[edge]),
    }
