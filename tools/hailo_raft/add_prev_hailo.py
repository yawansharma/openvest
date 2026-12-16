"""/comparison: under every frame, the RAFT-on-Hailo pictures of the 3 frames BEFORE it.   usage: add_prev_hailo.py <comparison_dir> <npz>...   (npz from pi_raft.py; frames looked up in all of them)"""
import sys, re, numpy as np, cv2
out = sys.argv[1].rstrip("/"); hl = {}
for f in sys.argv[2:]:
    D = np.load(f)
    for i, d in zip(D["ids"], D["disp"]): hl[int(i)] = d
F, B = 537.0, 0.06; h = 492 - int(0.12 * 492); PT = (448 - h) // 2; DMIN, DMAX = 0.4, 10.0
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
def paint(i, label):
    d = hl[i][PT:PT + h, 8:664]; ok = (d > 1) & (d < 77); dep = np.where(ok, F * B / np.maximum(d, 1e-3), np.nan)
    t = np.clip((np.log(np.nan_to_num(dep, nan=DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); cv2.imwrite(f"{out}/{i:06d}_hailo.jpg", banner(im, label), [cv2.IMWRITE_JPEG_QUALITY, 88])
html = open(out + "/index.html").read(); cur = [i for i in hl if not any((i + k) in hl for k in (1,)) or True]
ids = sorted({int(m) for m in re.findall(r"<b>frame (\d+)</b>", html)})
for i in ids:
    prev = [i - 3, i - 2, i - 1]
    if not all(p in hl for p in prev): print("missing", i, [p for p in prev if p not in hl]); continue
    for k, p in zip((3, 2, 1), prev): paint(p, f"RAFT on Hailo-8: frame {p} ({k} before {i})")
    if f"<!--prev{i}-->" in html: continue
    main = f"<a href={i:06d}_diff.jpg target=_blank><img loading=lazy src={i:06d}_diff.jpg></a></div></div>"
    if main in html:                              # main frames: a second row of the same grid
        row = f"<!--prev{i}--><div class=g>" + "".join(f"<a href={p:06d}_hailo.jpg target=_blank><img loading=lazy src={p:06d}_hailo.jpg></a>" for p in prev) + "</div>"
        html = html.replace(main, f"<a href={i:06d}_diff.jpg target=_blank><img loading=lazy src={i:06d}_diff.jpg></a></div>{row}</div>", 1)
    else:                                          # extra frames (inline row): add a line under it
        key = f"<a href={i:06d}_hailo.jpg target=_blank><img loading=lazy src={i:06d}_hailo.jpg style='width:19%'></a></div>"
        row = f"<!--prev{i}--><div style='margin:0 10px 10px'>previous 3 frames, RAFT on the Hailo-8 (oldest first): " + " ".join(f"<a href={p:06d}_hailo.jpg target=_blank><img loading=lazy src={p:06d}_hailo.jpg style='width:24%'></a>" for p in prev) + "</div>"
        if key in html: html = html.replace(key, key + row, 1)
        else: print("no anchor for", i)
open(out + "/index.html", "w").write(html); print("done", len(ids))
