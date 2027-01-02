import sys; sys.argv = ["x"]; sys.path.insert(0, "/tmp/work/v15/a7")
from multiprocessing import Pool
import firstlook as f
if __name__ == "__main__":
    with Pool(4) as pool:
        found = [x for part in pool.imap_unordered(f.one, [(100 + n, 2, 2) for n in range(24)]) for x in part]
    for x in found:
        if x[0] == "9" and x[3] != "9": print(x)
