"""Schematic of the conditional VAE used in the spray-width work.

Style follows the reference VAE figure (dark trapezoidal encoder/decoder,
red loss paths, blue latent block) but is faithful to the implementation in
02_train_conditional_vae_embed.py.
"""
import math
import os

import cairosvg

# write beside the other figures rather than to an absolute path
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

FONT = "DejaVu Serif, Times New Roman, Times, serif"
INK = "#111111"
SLAB = "#3f4145"
SLAB_TXT = "#ffffff"
RED = "#c1121f"
BLUE = "#1f4e9c"
GREEN = "#2e7d32"
GREY = "#4a4a4a"

W, H = 1640, 800
MID = 300

parts = []
A = parts.append


def txt(x, y, s, size=15, anchor="middle", fill=INK, italic=False, bold=False):
    A(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
      f'text-anchor="{anchor}" font-style="{"italic" if italic else "normal"}" '
      f'font-weight="{"bold" if bold else "normal"}">{s}</text>')


def box(x, y, w, h, stroke=INK, fill="#ffffff", rx=3, sw=1.6, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
      f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, stroke=INK, sw=1.8, head="arrow"):
    A(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
      f'stroke-width="{sw}" marker-end="url(#{head})"/>')


def path(d_, stroke=INK, sw=1.8, head="arrow"):
    A(f'<path d="{d_}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
      f'marker-end="url(#{head})"/>')


A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
A('<defs>')
for name, col in (("arrow", INK), ("arrowred", RED), ("arrowblue", BLUE)):
    A(f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
      f'markerHeight="7" orient="auto-start-reverse">'
      f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{col}"/></marker>')
A('</defs>')
A(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ---------------------------------------------------------------- input frame
box(40, MID - 62, 108, 124)
A(f'<path d="M 94 {MID-52} L 132 {MID+50} L 56 {MID+50} Z" fill="#9aa4b1" opacity="0.55"/>')
A(f'<path d="M 94 {MID-52} L 118 {MID+50} L 70 {MID+50} Z" fill="#5a6675" opacity="0.75"/>')
txt(94, MID - 92, 'x', 20, italic=True)
txt(94, MID - 72, 'measured frame', 12.5, fill=GREY)
txt(94, MID + 82, '1 &#215; 128 &#215; 128', 13, fill=GREY)

arrow(152, MID, 186, MID)

# ---------------------------------------------------------------- encoder
A(f'<path d="M 190 {MID-105} L 330 {MID-52} L 330 {MID+52} L 190 {MID+105} Z" '
  f'fill="{SLAB}" stroke="{INK}" stroke-width="1.4"/>')
txt(260, MID + 7, 'Encoder', 19, fill=SLAB_TXT)
txt(260, MID + 132, '4 &#215; [ Conv 4&#215;4, s2 &#8594; BN &#8594; ReLU ]', 12.5, fill=GREY)

arrow(334, MID, 366, MID)

# ---------------------------------------------------------------- feature map
box(370, MID - 44, 106, 88)
txt(423, MID - 8, 'h', 18, italic=True)
txt(423, MID + 15, '128&#215;8&#215;8', 12.5, fill=GREY)
txt(423, MID + 33, 'flatten &#8594; 8192', 11.5, fill=GREY)

arrow(480, MID, 512, MID)

# ---------------------------------------------------------------- concat (enc)
A(f'<circle cx="530" cy="{MID}" r="17" fill="#ffffff" stroke="{INK}" stroke-width="1.6"/>')
txt(530, MID + 7, '&#8741;', 19)
txt(530, MID - 28, 'concat', 12, fill=GREY)

arrow(548, MID, 582, MID)

# ---------------------------------------------------------------- mu / sigma
box(586, MID - 46, 74, 46)
txt(623, MID - 16, '&#956;', 21, italic=True)
box(586, MID, 74, 46)
txt(623, MID + 31, '&#963;', 21, italic=True)
txt(623, MID - 62, 'Linear( 8192 + 64 &#8594; L )', 12, fill=GREY)

arrow(664, MID, 694, MID)

# ---------------------------------------------------------------- latent block
lx, lw = 698, 134
box(lx, MID - 62, lw, 124, stroke=BLUE, fill="#eef3fb", sw=1.8)
pts = []
for i in range(81):
    u = -3.2 + 6.4 * i / 80
    gx = lx + 14 + (lw - 28) * (i / 80)
    gy = MID + 44 - 92 * math.exp(-0.5 * u * u)
    pts.append(f"{gx:.1f},{gy:.1f}")
A(f'<polyline points="{" ".join(pts)}" fill="#7aa7e0" fill-opacity="0.45" '
  f'stroke="{BLUE}" stroke-width="2"/>')
A(f'<line x1="{lx+10}" y1="{MID+44}" x2="{lx+lw-10}" y2="{MID+44}" stroke="{BLUE}" stroke-width="1.4"/>')
txt(lx + lw / 2, MID + 84, 'Latent distribution', 14, fill=BLUE)
txt(lx + lw / 2, MID + 104, 'z = &#956; + &#963; &#8857; &#949;,   &#949; ~ N (0, I )', 13, fill=GREY, italic=True)

arrow(lx + lw + 4, MID, lx + lw + 36, MID)

# ---------------------------------------------------------------- z
zx = lx + lw + 40
box(zx, MID - 34, 78, 68, stroke=GREEN, fill="#eef7ef", sw=1.8)
txt(zx + 39, MID + 2, 'z', 20, fill=GREEN, italic=True)
txt(zx + 39, MID + 23, 'L = 5', 12.5, fill=GREY, italic=True)

arrow(zx + 82, MID, zx + 114, MID)

# ---------------------------------------------------------------- decoder FC
fx = zx + 118
box(fx, MID - 44, 118, 88)
txt(fx + 59, MID - 8, 'Linear', 15)
txt(fx + 59, MID + 15, 'L &#8594; 8192', 12.5, fill=GREY, italic=True)
txt(fx + 59, MID + 33, 'reshape 128&#215;8&#215;8', 11.5, fill=GREY)

arrow(fx + 122, MID, fx + 154, MID)

# ---------------------------------------------------------------- concat (dec)
cx2 = fx + 174
A(f'<circle cx="{cx2}" cy="{MID}" r="17" fill="#ffffff" stroke="{INK}" stroke-width="1.6"/>')
txt(cx2, MID + 7, '&#8741;', 19)
txt(cx2, MID - 28, 'concat', 12, fill=GREY)
txt(cx2, MID - 46, '256&#215;8&#215;8', 12, fill=GREY)

arrow(cx2 + 18, MID, cx2 + 52, MID)

# ---------------------------------------------------------------- decoder
dx = cx2 + 56
A(f'<path d="M {dx} {MID-52} L {dx+140} {MID-105} L {dx+140} {MID+105} L {dx} {MID+52} Z" '
  f'fill="{SLAB}" stroke="{INK}" stroke-width="1.4"/>')
txt(dx + 70, MID + 7, 'Decoder', 19, fill=SLAB_TXT)
txt(dx + 70, MID + 132, '4 &#215; [ ConvT 4&#215;4, s2 ] &#8594; sigmoid', 12.5, fill=GREY)

arrow(dx + 144, MID, dx + 178, MID)

# ---------------------------------------------------------------- output frame
ox = dx + 182
box(ox, MID - 62, 108, 124)
A(f'<path d="M {ox+54} {MID-52} L {ox+92} {MID+50} L {ox+16} {MID+50} Z" fill="#9aa4b1" opacity="0.40"/>')
A(f'<path d="M {ox+54} {MID-52} L {ox+78} {MID+50} L {ox+30} {MID+50} Z" fill="#5a6675" opacity="0.60"/>')
txt(ox + 54, MID - 92, 'x&#770;', 20, italic=True)
txt(ox + 54, MID - 72, 'generated frame', 12.5, fill=GREY)
txt(ox + 54, MID + 82, '1 &#215; 128 &#215; 128', 13, fill=GREY)

# ---------------------------------------------------------------- prior + KL
box(lx - 6, 44, lw + 12, 48, stroke=RED, fill="#fdf0f0")
txt(lx + lw / 2, 76, 'N (0, I )', 20, fill=RED, italic=True)
arrow(lx + lw / 2, MID - 66, lx + lw / 2, 98, stroke=RED, head="arrowred")
txt(lx + lw / 2 + 14, 152, 'KL divergence', 14.5, anchor="start", fill=RED)
txt(lx + lw / 2 + 14, 172, '(free-bits floor, weight &#946; )', 12, anchor="start", fill=RED)

# ---------------------------------------------------------------- recon loss
path(f'M {ox+110} {MID} L 1596 {MID} L 1596 742 L 22 742 L 22 {MID} L 34 {MID}', stroke=RED, head="arrowred")
txt(800, 730,
    'Reconstruction loss &#8212; plume-weighted MSE, (1 + w &#183; x )( x&#770; &#8722; x )&#178; '
    '  [ + optional (1 &#8722; SSIM) term ]', 14, fill=RED)

# ---------------------------------------------------------------- condition
cbx, cbw, cby = 700, 320, 592
box(cbx, cby, cbw, 66, stroke=BLUE, fill="#eef3fb")
txt(cbx + cbw / 2, cby + 26, 'Condition c   (standardised)', 15, fill=BLUE)
txt(806, cby + 50, 'ln Ja', 14.5, anchor="end", italic=True)
txt(808, cby + 55, 'PZ', 10.5, anchor="start")
txt(824, cby + 50, ',&#8195;ln Oh ,&#8195;ln d', 14.5, anchor="start", italic=True)

emx, emy, emw, emh = 412, 470, 236, 58
box(emx, emy, emw, emh, stroke=BLUE, fill="#f7fafe")
txt(emx + emw / 2, emy + 24, 'Cond. MLP (encoder)', 14, fill=BLUE)
txt(emx + emw / 2, emy + 44, '3 &#8594; 64 &#8594; 64', 12.5, fill=GREY)

dmw, dmh = 256, 58
dmx, dmy = cx2 - dmw / 2, 470
box(dmx, dmy, dmw, dmh, stroke=BLUE, fill="#f7fafe")
txt(cx2, dmy + 24, 'Cond. MLP (decoder)', 14, fill=BLUE)
txt(cx2, dmy + 44, '3 &#8594; 64 &#8594; 8192 &#8594; 128&#215;8&#215;8', 12.5, fill=GREY)

path(f'M {cbx} {cby+33} L 530 {cby+33} L 530 {emy+emh+6}', stroke=BLUE, head="arrowblue")
path(f'M {cbx+cbw} {cby+33} L {cx2} {cby+33} L {cx2} {dmy+dmh+6}', stroke=BLUE, head="arrowblue")
path(f'M 530 {emy} L 530 {MID+20}', stroke=BLUE, head="arrowblue")
path(f'M {cx2} {dmy} L {cx2} {MID+20}', stroke=BLUE, head="arrowblue")

# ---------------------------------------------------------------- objective
box(40, 556, 372, 100, stroke=GREY, fill="#fafafa", dash="5 4", sw=1.3)
txt(226, 584, 'Training objective', 14.5, bold=True)
txt(226, 612, 'Loss = recon + &#946; ( t ) &#183; KL [ q ( z | x , c ) &#8214; N ( 0, I ) ]', 13, italic=True)
txt(226, 638, '&#946; linearly warmed up;  free-bits floor on the KL term', 12, fill=GREY)

# ---------------------------------------------------------------- generation
box(1186, 596, 250, 122, stroke=GREEN, fill="#f4faf5", dash="5 4", sw=1.3)
txt(1311, 624, 'Generation', 14, bold=True, fill=GREEN)
txt(1311, 648, 'at an unseen condition c*', 12.5, fill=GREY)
txt(1311, 674, 'z ~ N (0, I )', 14, italic=True)
txt(1311, 698, 'x&#770; = Decoder ( z , c* )', 14, italic=True)

A('</svg>')

svg = "\n".join(parts)
os.makedirs(OUT, exist_ok=True)
svg_path = os.path.join(OUT, "cvae_architecture.svg")
png_path = os.path.join(OUT, "cvae_architecture.png")
with open(svg_path, "w", encoding="utf-8") as f:
    f.write(svg)

cairosvg.svg2png(bytestring=svg.encode("utf-8"),
                 write_to=png_path,
                 output_width=W * 2, output_height=H * 2, background_color="white")
print(f"wrote {svg_path}\nwrote {png_path}")
