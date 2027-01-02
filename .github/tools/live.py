"""Plays the live check and keeps what can tell why it went wrong: pictures of the screen, and where the program hangs.

live.py SECONDS FOLDER OPTIONS OF verify.end_to_end ...
"""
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
    with mss.mss() as screens:
        print("monitors", screens.monitors, flush=True)
        while True:
            shot = np.asarray(screens.grab(screens.monitors[0]))[:, :, :3]
            after = time.monotonic() - began
            cv2.imwrite(str(folder / f"{after:05.0f}.jpg"), shot, [cv2.IMWRITE_JPEG_QUALITY, 70])
            time.sleep(1.5 if after < 40 else 10)


if __name__ == "__main__":
    seconds, folder, *options = sys.argv[1:]
    faulthandler.dump_traceback_later(float(seconds), exit=True)
    threading.Thread(target=watch, args=(pathlib.Path(folder),), daemon=True).start()
    sys.argv = ["end_to_end", *options]
    runpy.run_module("blackjack_coach.verify.end_to_end", run_name="__main__")
