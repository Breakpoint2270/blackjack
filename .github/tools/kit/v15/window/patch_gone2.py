import pathlib
p = pathlib.Path("/tmp/work/v15/window/gone2.py")
s = p.read_text()
s = s.replace("    same = both & ~strange\n", "    same = both & ~strange\n    as_it_was = (cv2.absdiff(k.table, table).max(axis=2) <= mem._SAME).astype(np.float32)\n    same &= cv2.resize(as_it_was, mem._cells(table), interpolation=cv2.INTER_AREA) >= mem._UNCHANGED\n")
s = s.replace('"-" if not strange[row, c]', '("-" if same[row, c] else "~") if not strange[row, c]')
p.write_text(s)
