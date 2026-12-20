"""Exercise the actual C++ detector against independent OpenCV reference images."""
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np


db = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_100)
blank = np.full((240, 320), 245, dtype=np.uint8)


def marker(code, x=96, y=56, size=128, rotation=0, dictionary=db):
    frame = blank.copy()
    tag = cv.aruco.generateImageMarker(dictionary, code, size)
    frame[y:y+size, x:x+size] = np.rot90(tag, rotation)
    return frame


def exercise(proc):
    checks = 0

    def check(frame, expected, cached=False):
        nonlocal checks
        proc.stdin.write(frame.tobytes())
        proc.stdin.flush()
        result = tuple(map(int, proc.stdout.readline().split()))
        if result != (expected, int(cached)):
            raise AssertionError(f"case {checks}: expected {(expected, cached)}, got {result}")
        checks += 1

    for code in range(100):
        for rotation in range(4):
            check(blank, -1)
            frame = marker(code, rotation=rotation)
            check(frame, code)
            check(frame, code, True)
            check(np.fliplr(frame), code, True)

    # Replace the ID without moving, then jump to a different part of the frame.
    check(marker(0), 0, True)
    check(marker(99, 8, 8, 40), 99)
    check(marker(21, 264, 184, 48), 21)
    check(blank, -1)

    rng = np.random.default_rng(42)
    src = np.float32([[0, 0], [159, 0], [159, 159], [0, 159]])
    for code in range(100):
        check(blank, -1)
        dst = np.float32([[89, 46], [217, 62], [233, 185], [70, 172]])
        transform = cv.getRotationMatrix2D((160, 120), code * 13, 0.79)
        dst = cv.transform(dst[None], transform)[0]
        tag = cv.aruco.generateImageMarker(db, code, 160)
        frame = cv.warpPerspective(tag, cv.getPerspectiveTransform(src, dst),
                                   (320, 240), borderValue=255)
        frame = cv.GaussianBlur(frame, (5, 5), 1.0)
        frame = 30 + frame * 0.65 + rng.normal(0, 4, frame.shape)
        frame += np.linspace(-20, 20, 320)
        check(np.uint8(frame.clip(0, 255)), code)

    # Unknown, corrupt, cropped, featureless and noisy inputs.
    other = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_1000)
    for code in range(100, 1000):
        check(marker(code, dictionary=other), -1)
    for name in (cv.aruco.DICT_4X4_100, cv.aruco.DICT_5X5_100, cv.aruco.DICT_7X7_100):
        check(marker(12, dictionary=cv.aruco.getPredefinedDictionary(name)), -1)
    damaged = marker(17)
    damaged[72:88, 112:128] ^= 255
    check(damaged, -1)
    check(marker(17, 0, 0), -1)
    for value in (0, 100, 255):
        check(np.full_like(blank, value), -1)
    for _ in range(50):
        check(rng.integers(0, 256, blank.shape, dtype=np.uint8), -1)

    # A display with a white margin against a dark background, plus clutter.
    for i, size in enumerate((40, 64, 96, 128, 160, 192)):
        check(blank, -1)
        frame = np.full_like(blank, 30)
        x, y = 160 - size // 2, 120 - size // 2
        margin = size // 8
        frame[y-margin:y+size+margin, x-margin:x+size+margin] = 220
        frame[y:y+size, x:x+size] = cv.aruco.generateImageMarker(db, i, size)
        cv.putText(frame, "ID", (8, 28), cv.FONT_HERSHEY_SIMPLEX, 0.6, 250, 2)
        check(frame, i)

    # A connected comb and many isolated components stress the scanline stack.
    comb = blank.copy()
    comb[::4, :] = 0
    comb[:, ::4] = 0
    check(comb, -1)
    check(255 - comb, -1)

    print(f"Passed {checks} frames")


def tracking(proc):
    checks = 0

    def check(frame, expected, center=None, cached=None):
        nonlocal checks
        proc.stdin.write(frame.tobytes())
        proc.stdin.flush()
        code, fast, x, y, *corners = map(float, proc.stdout.readline().split())
        assert code == expected, (checks, code, expected)
        if cached is not None:
            assert fast == cached, (checks, fast)
        if center is None:
            assert not any([x, y, *corners])
        else:
            assert np.linalg.norm(np.array([x, y]) - center) < 1, (checks, x, y, center)
            quad = np.array(corners).reshape(4, 2)
            assert cv.contourArea(quad.astype('float32'), oriented=True) > 0
        checks += 1
        return np.array(corners).reshape(4, 2)

    for code in range(100):
        for r in range(4):
            check(blank, -1)
            for i in range(5):
                frame = marker(code, 96+i, 56-i, rotation=r)
                quad = check(frame, code, [159.5+i, 119.5-i], i != 0)
                np.testing.assert_allclose(quad.min(axis=0), [95.5+i, 55.5-i], atol=0.1)
                np.testing.assert_allclose(quad.max(axis=0), [223.5+i, 183.5-i], atol=0.1)
            check(np.fliplr(frame), code, [155.5, 115.5])
    check(marker(0, 18, 12, 64), 0, [49.5, 43.5], False)
    check(marker(88, 18, 12, 64), 88, [49.5, 43.5], True)
    src = np.float32([[0, 0], [159, 0], [159, 159], [0, 159]])
    dst = np.float32([[99, 56], [210, 61], [242, 190], [52, 179]])
    transform = cv.getPerspectiveTransform(src, dst)
    tag = cv.aruco.generateImageMarker(db, 23, 160)
    frame = cv.warpPerspective(tag, transform, (320, 240), borderValue=255)
    center = cv.perspectiveTransform(np.float32([[[79.5, 79.5]]]), transform)[0, 0]
    check(frame, 23, center)
    check(blank, -1)
    print(f"Passed {checks} tracking frames")


if __name__ == "__main__":
    with subprocess.Popen([str(Path(sys.argv[1]).resolve())], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as runner:
        exercise(runner)
        runner.stdin.close()
        if runner.wait():
            raise SystemExit(runner.returncode)
    with subprocess.Popen([str(Path(sys.argv[1]).resolve()), 'track'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as runner:
        tracking(runner)
        runner.stdin.close()
        if runner.wait():
            raise SystemExit(runner.returncode)
