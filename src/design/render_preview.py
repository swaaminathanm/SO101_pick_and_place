"""Render a crisp 4-panel shaded preview PNG using PIL from _render_tris.json."""
import json
import math
import os
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "_render_tris.json")
OUT_PNG = os.path.join(SCRIPT_DIR, "assembly_preview.png")

with open(DATA_PATH) as f:
    tris = json.load(f)


def vec_sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def vec_cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def vec_norm(v):
    l = math.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])
    return (v[0]/l, v[1]/l, v[2]/l) if l > 1e-9 else (0.0, 0.0, 1.0)
def vec_dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def make_basis(az_deg, el_deg):
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    # View direction (toward camera)
    vx = math.cos(el) * math.cos(az)
    vy = math.cos(el) * math.sin(az)
    vz = math.sin(el)
    v = (vx, vy, vz)
    up_w = (0.0, 0.0, 1.0) if abs(vz) < 0.98 else (1.0, 0.0, 0.0)
    right = vec_norm(vec_cross(up_w, v))
    up = vec_norm(vec_cross(v, right))
    return right, up, v


def render_view(w, h, az_deg, el_deg, title, center=(40.0, 0.0, 190.0), scale=1.05, show_lidar_line=False, show_floor_grid=True):
    img = Image.new("RGB", (w, h), (246, 248, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    right, up, view = make_basis(az_deg, el_deg)
    light = vec_norm(vec_sub((right[0]*0.4 + up[0]*0.65 + view[0]*0.7,
                               right[1]*0.4 + up[1]*0.65 + view[1]*0.7,
                               right[2]*0.4 + up[2]*0.65 + view[2]*0.7), (0, 0, 0)))

    def proj(p):
        d = vec_sub(p, center)
        sx = w * 0.5 + vec_dot(d, right) * scale
        sy = h * 0.53 - vec_dot(d, up) * scale
        sz = vec_dot(d, view)
        return sx, sy, sz

    # Floor grid (subtle)
    if show_floor_grid:
        for gx in range(-300, 601, 100):
            p0 = proj((gx, -250, 0)); p1 = proj((gx, 250, 0))
            draw.line([(p0[0], p0[1]), (p1[0], p1[1])], fill=(216, 222, 232), width=1)
        for gy in range(-250, 251, 100):
            p0 = proj((-300, gy, 0)); p1 = proj((600, gy, 0))
            draw.line([(p0[0], p0[1]), (p1[0], p1[1])], fill=(216, 222, 232), width=1)

    # Painter's algorithm sort
    draw_list = []
    for p0, p1, p2, col, alpha in tris:
        q0 = proj(p0); q1 = proj(p1); q2 = proj(p2)
        depth = (q0[2] + q1[2] + q2[2]) / 3.0
        n = vec_norm(vec_cross(vec_sub(p1, p0), vec_sub(p2, p0)))
        ndotl = abs(vec_dot(n, light))
        shade = 0.42 + 0.58 * ndotl
        r = min(255, int(col[0] * shade))
        g = min(255, int(col[1] * shade))
        b = min(255, int(col[2] * shade))
        a = int(alpha * 255)
        draw_list.append((depth, [(q0[0], q0[1]), (q1[0], q1[1]), (q2[0], q2[1])], (r, g, b, a)))

    draw_list.sort(key=lambda t: t[0])
    for _, poly, rgba in draw_list:
        draw.polygon(poly, fill=rgba)

    if show_lidar_line:
        # Dashed green LiDAR scan plane Z = 433 mm
        p0 = proj((-280, 0, 433)); p1 = proj((520, 0, 433))
        draw.line([(p0[0], p0[1]), (p1[0], p1[1])], fill=(16, 175, 130, 220), width=2)
        # Camera sightline from (-158, 54, 358) to floor pickup center (360, 0, 0)
        c0 = proj((-158, 54, 358)); c1 = proj((360, 0, 0))
        draw.line([(c0[0], c0[1]), (c1[0], c1[1])], fill=(230, 90, 40, 210), width=2)
        draw.text((p0[0] + 6, p0[1] - 18), "360° LiDAR plane (Z=433 mm — clears arm)", fill=(12, 128, 96))
        draw.text((c0[0] + 18, c0[1] + 10), "Mast cam sightline", fill=(190, 62, 20))

    draw.rectangle([(0, 0), (w - 1, h - 1)], outline=(185, 194, 208), width=2)
    draw.rectangle([(0, 0), (w - 1, 30)], fill=(32, 42, 58))
    draw.text((12, 8), title, fill=(240, 245, 252))
    return img


W, H = 760, 560
p_iso = render_view(W, H, az_deg=38, el_deg=26, title="1. Isometric 3/4 View (Real SO-101 Arm + Mobile Base)", center=(55, 0, 175), scale=0.88)
p_side = render_view(W, H, az_deg=-90, el_deg=0, title="2. Side Elevation (+X Forward →) — Bin, Arm & LiDAR Clearance", center=(90, 0, 205), scale=0.82, show_lidar_line=True)
p_top = render_view(W, H, az_deg=0, el_deg=90, title="3. Top Plan View (220×220 Split Deck + Bin + E-Stop + Pickup Zone)", center=(85, 0, 120), scale=0.84)
p_front = render_view(W, H, az_deg=0, el_deg=0, title="4. Front View (296 mm Wide — Fits Every Doorway)", center=(40, 0, 195), scale=0.92)

sheet = Image.new("RGB", (W * 2, H * 2 + 44), (255, 255, 255))
sheet.paste(p_iso, (0, 44))
sheet.paste(p_side, (W, 44))
sheet.paste(p_top, (0, H + 44))
sheet.paste(p_front, (W, H + 44))
hdr = ImageDraw.Draw(sheet)
hdr.rectangle([(0, 0), (W * 2, 44)], fill=(20, 28, 42))
hdr.text((18, 14), "SO-101 Mobile Manipulator (Baby Cloth Diaper Tidy Bot) — FreeCAD 1.1.4 Parametric Assembly  |  457 × 296 × 445 mm  |  0 Overlaps  |  16/16 STLs fit 220×220 bed", fill=(245, 248, 252))

sheet.save(OUT_PNG)
os.remove(DATA_PATH)
print("Saved preview:", OUT_PNG)
