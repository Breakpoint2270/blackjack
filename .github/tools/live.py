"""Plays the live check and keeps what can tell why it went wrong: pictures of the screen, and where the program hangs.

live.py SECONDS FOLDER OPTIONS OF verify.end_to_end ...
"""
import base64
import faulthandler
import pathlib
import runpy
import sys
import threading
import time


def watch(folder: pathlib.Path) -> None:
    import cv2
    import mss
    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    told = [4.0, 12.0, 20.0, 30.0, 60.0, 100.0]
    with mss.mss() as screens:
        print("monitors", screens.monitors, flush=True)
        while True:
            shot = np.asarray(screens.grab(screens.monitors[0]))[:, :, :3]
            after = time.monotonic() - began
            cv2.imwrite(str(folder / f"{after:05.0f}.jpg"), shot, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if told and after >= told[0]:  # a small picture for the log, which can be read from everywhere
                told.pop(0)
                small = cv2.resize(shot, (960, round(960 * shot.shape[0] / shot.shape[1])), interpolation=cv2.INTER_AREA)
                code = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 45])[1]).decode()
                for n in range(0, len(code), 4000):
                    print(f"PICTURE {folder.name} {after:05.1f} {n // 4000:03d} {code[n : n + 4000]}", flush=True)
            time.sleep(1.5 if after < 40 else 10)


if __name__ == "__main__":
    seconds, folder, *options = sys.argv[1:]
    faulthandler.dump_traceback_later(float(seconds), exit=True)
    threading.Thread(target=watch, args=(pathlib.Path(folder),), daemon=True).start()
    sys.argv = ["end_to_end", *options]
    runpy.run_module("blackjack_coach.verify.end_to_end", run_name="__main__")
