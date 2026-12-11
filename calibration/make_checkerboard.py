#!/usr/bin/env python3
"""Generate a printable checkerboard PDF at exact physical size.
Usage: make_checkerboard.py [--cols 10 --rows 7 --square 25 --out checkerboard_9x6_25mm.pdf]
cols/rows = number of SQUARES; inner corners = (cols-1) x (rows-1).
Print at 100% / 'Actual size' (NOT 'fit to page')."""
import argparse
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

p = argparse.ArgumentParser()
p.add_argument("--cols", type=int, default=10)
p.add_argument("--rows", type=int, default=7)
p.add_argument("--square", type=float, default=25.0, help="square size in mm")
p.add_argument("--out", default=None)
a = p.parse_args()
out = a.out or f"checkerboard_{a.cols-1}x{a.rows-1}_{a.square:g}mm.pdf"

W, H = landscape(A4)
bw, bh = a.cols * a.square * mm, a.rows * a.square * mm
assert bw <= W - 20*mm and bh <= H - 30*mm, "board too large for A4 landscape"
x0, y0 = (W - bw) / 2, (H - bh) / 2 + 3*mm

c = canvas.Canvas(out, pagesize=(W, H))
c.setFillColorRGB(0, 0, 0)
for r in range(a.rows):
    for k in range(a.cols):
        if (r + k) % 2 == 0:
            c.rect(x0 + k*a.square*mm, y0 + (a.rows-1-r)*a.square*mm,
                   a.square*mm, a.square*mm, stroke=0, fill=1)
c.setFont("Helvetica", 8)
c.drawString(x0, 10*mm,
    f"Checkerboard {a.cols}x{a.rows} squares | inner corners {a.cols-1}x{a.rows-1} | square = {a.square:g} mm | print at 100% (actual size)")
# 50 mm verification ruler
c.setLineWidth(0.5)
c.line(W - 70*mm, 12*mm, W - 20*mm, 12*mm)
for t in (0, 50):
    c.line(W - 70*mm + t*mm, 10*mm, W - 70*mm + t*mm, 14*mm)
c.drawString(W - 70*mm, 6*mm, "this line must measure 50 mm")
c.showPage(); c.save()
print(out, f"- board {a.cols*a.square:g} x {a.rows*a.square:g} mm, inner corners {a.cols-1}x{a.rows-1}")
