"""Like live_diag.py, but it also keeps the pictures between two times (seconds since the first look).
live_frames.py OUT.pkl FOLDER FROM TO OPTIONS OF verify.end_to_end"""
import sys, os
sys.argv[1:], rest = sys.argv[1:], None
out, folder, first, last = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
os.makedirs(folder, exist_ok=True)
sys.argv = [sys.argv[0], out, *sys.argv[5:]]
exec(compile(open("/tmp/work/v15/scratch/live_diag.py").read().split('if __name__')[0], "live_diag", "exec"))
import cv2, time
look = eyes._Looker.look
begin = []
def keeping(self, *args, **kwargs):
    picture, t = args[0], args[1]
    if not begin: begin.append(t)
    if first <= t - begin[0] <= last:
        import numpy as np
        p = picture if isinstance(picture, np.ndarray) else getattr(picture, "image", picture)
        cv2.imwrite(f"{folder}/{t - begin[0]:07.3f}.png", p[:, :, :3], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return look(self, *args, **kwargs)
eyes._Looker.look = keeping
if __name__ == "__main__":
    sys.exit(end_to_end.main(sys.argv[2:]))
