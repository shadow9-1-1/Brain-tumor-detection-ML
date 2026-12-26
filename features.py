"""Extract 12 foreground shape, 168 texture and 9 intensity features per slice."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from dataset import ROOT, read_image, unique_images

CACHE = Path("artifacts/features.npz")
cv2.setNumThreads(1)


def preprocess(image):
    image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    if image.std() < 1e-6:
        raise ValueError("Empty or constant image")
    z = (image - image.mean()) / image.std()
    gray = np.clip(128 + 40 * z, 0, 255).astype(np.uint8)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # Four-neighbor Perona-Malik diffusion in standardized intensity units.
    u = enhanced.astype(np.float32) / 40
    for _ in range(5):
        flux = np.zeros_like(u)
        for axis in (0, 1):
            delta = np.diff(u, axis=axis)
            flow = delta * np.exp(-(delta / 0.75) ** 2)
            if axis == 0:
                flux[:-1] += flow
                flux[1:] -= flow
            else:
                flux[:, :-1] += flow
                flux[:, 1:] -= flow
        u += 0.2 * flux
    return np.clip(u * 40, 0, 255).astype(np.uint8)


def foreground(gray):
    """Estimate a foreground outline, without assuming tumor annotations."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea, default=None)
    if contour is None or len(contour) < 5 or cv2.contourArea(contour) < 10:
        raise ValueError("Cannot identify foreground")
    mask = cv2.drawContours(np.zeros_like(gray), [contour], -1, 255, cv2.FILLED)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.contourArea(cv2.convexHull(contour))
    (cx, cy), (minor, major), angle = cv2.fitEllipse(contour)
    _, _, width, height = cv2.boundingRect(contour)
    shape = [
        area, perimeter, 4 * np.pi * area / perimeter**2, area / hull,
        np.sqrt(max(0, 1 - (minor / max(major, 1e-6))**2)), angle,
        major, minor, width / height, area / (width * height), cx, cy,
    ]
    return mask, shape


def glcm_features(gray, mask):
    # Symmetric co-occurrence matrices at 16 gray levels. Both pixels must be inside.
    levels = gray // 16
    i, j = np.indices((16, 16))
    difference = (i - j)**2
    for d in (1, 3, 5):
        for dy, dx in ((0, d), (d, d), (d, 0), (d, -d)):
            left = np.s_[:len(gray)-dy, max(0, -dx):gray.shape[1]-max(0, dx)]
            right = np.s_[dy:, max(0, dx):gray.shape[1]+min(0, dx)]
            valid = (mask[left] & mask[right]) != 0
            pairs = 16 * levels[left][valid] + levels[right][valid]
            counts = np.bincount(pairs, minlength=256).reshape(16, 16)
            p = (counts + counts.T) / max(1, 2 * len(pairs))
            mean = (p * i).sum()
            var = (p * (i - mean)**2).sum()
            yield (p * difference).sum()
            yield (p * (i - mean) * (j - mean)).sum() / var if var > 1e-10 else 1.0
            yield np.sqrt((p * p).sum())
            yield (p / (1 + difference)).sum()


def gabor_features(gray, mask):
    # Ten values per filter: mean and standard deviation globally and per quadrant.
    regions = [np.s_[:, :]] + [np.s_[y:y+128, x:x+128] for y in (0, 128) for x in (0, 128)]
    for wavelength in (4, 8, 16):
        for angle in np.arange(4) * np.pi / 4:
            kernel = cv2.getGaborKernel((31, 31), wavelength / 2, angle, wavelength, 0.75, 0)
            kernel -= kernel.mean()
            response = np.abs(cv2.filter2D(gray, cv2.CV_32F, kernel / np.linalg.norm(kernel)))
            for region in regions:
                mean, std = cv2.meanStdDev(response[region], mask=mask[region])
                yield mean.item()
                yield std.item()


def extract(path):
    gray = preprocess(read_image(path))
    mask, shape = foreground(gray)
    values = gray[mask > 0].astype(float)
    z = (values - values.mean()) / max(values.std(), 1e-8)
    intensity = [
        values.mean(), np.median(values), values.std(), np.mean(z**3), np.mean(z**4) - 3,
        *np.percentile(values, [10, 25, 75, 90]),
    ]
    row = np.array([*shape, *glcm_features(gray, mask), *gabor_features(gray, mask), *intensity])
    if row.shape != (189,) or not np.isfinite(row).all():
        raise ValueError(f"Invalid features for {path}")
    return row


def main():
    paths = unique_images(ROOT)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row in pool.map(extract, paths, chunksize=16):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(f"Processed {len(rows)}/{len(paths)}", flush=True)
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, X=np.stack(rows), y=[p.parent.name for p in paths],
                        paths=[p.as_posix() for p in paths])
    print(f"Saved {len(rows)} feature vectors to {CACHE}")


if __name__ == "__main__":
    main()
