"""How long the parts of screen mode take on this computer. speed.py [--table]: with the practice table on the screen."""
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def spread(times):
    times = sorted(1000 * t for t in times)
    return f"median {times[len(times) // 2]:6.1f} ms, 90% {times[int(0.9 * len(times))]:6.1f}, longest {times[-1]:6.1f}"


def main() -> None:
    import cv2
    import numpy as np

    from blackjack_coach.config import VisionConfig
    from blackjack_coach.interfaces import Calibration, Rect, Rules
    from blackjack_coach.vision import load_rank_model
    from blackjack_coach.vision.capture import ScreenGrabber
    from blackjack_coach.vision.mock.looks import themed_look
    from blackjack_coach.vision.mock.play import mock_scene
    from blackjack_coach.vision.watcher import TableWatcher

    print(platform.platform(), platform.processor(), "cores", os.cpu_count(), "OpenCV threads", cv2.getNumThreads(), cv2.getCPUTickCount() and cv2.useOptimized())
    began = time.perf_counter()
    for _ in range(20):
        sum(i * i for i in range(300_000))
    print(f"pure Python: {1000 * (time.perf_counter() - began) / 20:.1f} ms")
    a = np.random.default_rng(1).random((600, 600), np.float32)
    began = time.perf_counter()
    for _ in range(20):
        a @ a
    print(f"numpy product: {1000 * (time.perf_counter() - began) / 20:.1f} ms")
    model = load_rank_model()
    for seats, size in ((0, (1100, 720)), (2, (1100, 720)), (2, (1512, 806))):
        scene = mock_scene(4000000, seats=seats, size=size, rules=Rules(decks=8), look=themed_look("trainer", seed=4000000, seats=seats), rounds=2, decision_delay=1.0, animated=True)
        line = scene.timeline
        watcher = TableWatcher(Calibration(Rect(0, 0, *size), line.dealer_zone, line.player_zone), VisionConfig(), model=model)
        drawn, read, t = [], [], 0.0
        while line.finished_at is None or t <= line.finished_at:
            line.advance(t)
            began = time.perf_counter()
            frame = scene.frame(t).copy()
            drawn.append(time.perf_counter() - began)
            began = time.perf_counter()
            watcher.process(frame, t)
            read.append(time.perf_counter() - began)
            t += 1 / 15
        print(f"{seats} others, {size}: {len(read)} pictures; drawn in {spread(drawn)}; read in {spread(read)}", flush=True)
    grabber = ScreenGrabber()
    print("screens", grabber.screens())
    for name, region in (("1100x720", Rect(20, 20, 1100, 720)), ("1500x800", Rect(20, 20, 1500, 800))):
        took = []
        for _ in range(60):
            began = time.perf_counter()
            grabber.grab(region)
            took.append(time.perf_counter() - began)
            time.sleep(0.03)
        print(f"grabbing {name}: {spread(took)}", flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        truth = Path(folder) / "truth.jsonl"
        table = subprocess.Popen([sys.executable, "-m", "blackjack_coach.vision.mock_table", "--seed", "4000000", "--theme", "trainer", "--seats", "2", "--rounds", "4", "--pos", "20,20", "--truth", str(truth), "--start-after", "1"])
        time.sleep(4)
        took = []
        for _ in range(150):
            began = time.perf_counter()
            grabber.grab(Rect(20, 20, 1100, 720))
            took.append(time.perf_counter() - began)
            time.sleep(0.04)
        print(f"grabbing while the table plays: {spread(took)}")
        window = next(f for f in map(json.loads, truth.read_text().splitlines()) if f["type"] == "window")
        x, y, w, h = (window[k] for k in "xywh")
        watcher = TableWatcher(Calibration(Rect(x, y, w, h), window["dealer_zone"], window["player_zone"]), VisionConfig(), model=model)
        grabbed, read, rounds = [], [], []
        last = None
        while table.poll() is None:
            began = time.perf_counter()
            frame = grabber.grab(Rect(x, y, w, h))
            middle = time.perf_counter()
            watcher.process(frame, time.monotonic())
            end = time.perf_counter()
            grabbed.append(middle - began)
            read.append(end - middle)
            if last is not None:
                rounds.append(end - last)
            last = end
            time.sleep(max(0.005, 1 / 15 - (end - began)))
        print(f"watching it live, {len(read)} pictures: grabbed in {spread(grabbed)}; read in {spread(read)}; from one to the next {spread(rounds)}")


if __name__ == "__main__":
    main()
