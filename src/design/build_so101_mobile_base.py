"""
Parametric FreeCAD 1.1.4 builder for the SO-101 Mobile Manipulator (Baby Cloth Diaper Tidy Bot).

Run headless via Snap FreeCAD:
    /snap/bin/freecad -c /home/swami/Workspace/SO101_pick_and_place/cad/so101_mobile_base/build_so101_mobile_base.py

Outputs (in this directory):
    - so101_mobile_base.FCStd   (native FreeCAD doc with Params spreadsheet, groups, colors, real SO-101 arm meshes)
    - so101_mobile_base.step    (neutral AP214/AP242 STEP export of the mobile base assembly)
    - stl/*.stl                 (individual 3D-printable STLs oriented flat for 220x220 mm bed)
    - manifest.json             (dimensions, volume, mass estimates, bed-fit checks, BOM summary)
"""

import json
import math
import os
import sys

import FreeCAD
import Mesh
import Part
from FreeCAD import Placement, Rotation, Vector

# =============================================================================
# 1. PATHS
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
WORKSPACE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SO101_MESH_DIR = os.path.join(WORKSPACE_ROOT, "assets", "config", "meshes")
STL_DIR = os.path.join(SCRIPT_DIR, "stl")
os.makedirs(STL_DIR, exist_ok=True)

OUT_FCSTD = os.path.join(SCRIPT_DIR, "so101_mobile_base.FCStd")
OUT_STEP = os.path.join(SCRIPT_DIR, "so101_mobile_base.step")
OUT_MANIFEST = os.path.join(SCRIPT_DIR, "manifest.json")

# =============================================================================
# 2. PARAMETRIC DIMENSIONS (mm) — all recorded in FreeCAD Spreadsheet 'Params'
#    Coordinate frame: +X = forward, +Y = left, +Z = up, Z=0 = floor
# =============================================================================
P = {
    # Bed constraints
    "bed_x": 220.0,
    "bed_y": 220.0,

    # Chassis footprint (splits at X = split_x into Front & Rear decks, each <= 210x210)
    "chassis_x_min": -230.0,     # rear edge (behind cargo bin & clear for mast)
    "chassis_x_max": 180.0,      # front edge (behind soft foam bumper)
    "chassis_width": 210.0,      # Y in [-105, +105]
    "split_x": -20.0,            # Front: [-20, 180] = 200 mm; Rear: [-230, -20] = 210 mm
    "corner_r": 16.0,

    # Double-deck sandwich vertical stack
    "lower_deck_z": 28.0,        # bottom face -> 28 mm ground clearance for rugs/thresholds
    "lower_deck_t": 5.0,         # Z in [28, 33]
    "bay_height": 50.0,          # electronics bay Z in [33, 83]
    "upper_deck_t": 6.0,         # Z in [83, 89]

    # Drivetrain: 2WD diff-drive (80 mm wheels) + rear swivel caster + front anti-tip skid
    "wheel_d": 80.0,
    "wheel_w": 26.0,
    "wheel_axle_x": 52.0,        # shifted forward to support SO-101 loads & clear joiner plates
    "track_width": 270.0,        # wheel center Y = +/-135 mm (outer width ~296 mm)
    "motor_d": 37.0,             # 37D/25D geared DC motor with encoder (clearance fit)
    "motor_len": 65.0,
    "motor_mount_t": 6.0,
    "caster_x": -185.0,          # rear swivel caster center
    "caster_wheel_d": 36.0,      # total caster height ~28 mm from floor to lower deck bottom
    "antitip_x": 156.0,          # front safety anti-tip skid (2 mm above floor)
    "antitip_clearance": 3.0,

    # SO-101 Arm mounting (real base_so101_v2.obj footprint: X[-22.4,64.6], Y[-55.5,55.5])
    "arm_base_x": 105.0,         # arm URDF base_link origin
    "arm_riser_t": 8.0,          # arm base sits at Z = 89 + 8 = 97 mm
    "arm_riser_len": 112.0,      # X in [68, 180] clamped/bolted at front
    "arm_riser_wid": 130.0,      # Y in [-65, +65]

    # Removable onboard cargo bin (behind SO-101, inside rear pitch-back drop zone X[-196,-71])
    "bin_x_min": -186.0,
    "bin_x_max": 10.0,           # length = 196 mm
    "bin_wid": 186.0,            # Y in [-93, +93]
    "bin_height": 88.0,          # top rim Z = 89 + 88 = 177 mm (easy arm drop-in clearance)
    "bin_wall": 3.2,
    "bin_floor": 4.0,
    "bin_cradle_h": 22.0,

    # Operator controls (offset sideways so arm rear arc stays unobstructed)
    "estop_x": 40.0,
    "estop_y": -74.0,
    "switch_x": 40.0,
    "switch_y": 74.0,

    # Baby-safe soft front bumper (TPU / EVA foam strip carrier)
    "bumper_depth": 18.0,        # extends to X = +198 mm
    "bumper_h": 34.0,

    # Rear LiDAR + Camera Mast (behind cargo bin — NEVER blocks arm rear drop arc!)
    "mast_x": -212.0,            # mast centerline X (rear of deck [-230..-194])
    "mast_lower_h": 170.0,       # Z = 89..259 (fits 220 bed upright/flat)
    "mast_upper_h": 136.0,       # Z = 259..395 (LiDAR plate bottom = 395, scan plane ~420 mm)
    "lidar_plate_t": 8.0,
    "lidar_plate_size": 94.0,
    "cam_z": 362.0,              # mast camera optical center height
    "cam_y": 54.0,               # slightly left-offset to peek cleanly past stowed arm
    "cam_tilt_deg": 34.0,        # tilted down toward pickup sweet spot (X ~ +360, Z = 0)

    # Fasteners & FDM tolerances
    "m4_clear_d": 4.5,
    "m4_insert_d": 5.6,
    "m3_clear_d": 3.4,
    "standoff_od": 18.0,
    "fdm_clear": 0.4,
}

# Derived values
LOWER_TOP_Z = P["lower_deck_z"] + P["lower_deck_t"]       # 33
UPPER_BOT_Z = LOWER_TOP_Z + P["bay_height"]               # 83
UPPER_TOP_Z = UPPER_BOT_Z + P["upper_deck_t"]             # 89
ARM_Z = UPPER_TOP_Z + P["arm_riser_t"]                    # 97
HALF_W = P["chassis_width"] / 2.0                         # 105
WHEEL_CENTER_Z = P["wheel_d"] / 2.0                       # 40
WHEEL_CENTER_Y = P["track_width"] / 2.0                   # 135
MAST_BASE_Z = UPPER_TOP_Z                                 # 89
MAST_MID_Z = MAST_BASE_Z + P["mast_lower_h"]              # 259
MAST_TOP_Z = MAST_MID_Z + P["mast_upper_h"]               # 395


# =============================================================================
# 3. HELPER GEOMETRY FUNCTIONS
# =============================================================================
def rounded_rect_prism(x0, x1, y0, y1, z0, h, r=8.0):
    """Extrude a rounded rectangle in XY from z0 upward by h."""
    dx = x1 - x0
    dy = y1 - y0
    r = max(0.0, min(r, dx * 0.45, dy * 0.45))
    if r < 0.2:
        return Part.makeBox(dx, dy, h, Vector(x0, y0, z0))
    pts = [
        Vector(x0 + r, y0, z0),
        Vector(x1 - r, y0, z0),
        Vector(x1, y0 + r, z0),
        Vector(x1, y1 - r, z0),
        Vector(x1 - r, y1, z0),
        Vector(x0 + r, y1, z0),
        Vector(x0, y1 - r, z0),
        Vector(x0, y0 + r, z0),
    ]
    c1 = Vector(x1 - r + r * 0.7071, y0 + r - r * 0.7071, z0)
    c2 = Vector(x1 - r + r * 0.7071, y1 - r + r * 0.7071, z0)
    c3 = Vector(x0 + r - r * 0.7071, y1 - r + r * 0.7071, z0)
    c4 = Vector(x0 + r - r * 0.7071, y0 + r - r * 0.7071, z0)
    edges = [
        Part.makeLine(pts[0], pts[1]),
        Part.Arc(pts[1], c1, pts[2]).toShape(),
        Part.makeLine(pts[2], pts[3]),
        Part.Arc(pts[3], c2, pts[4]).toShape(),
        Part.makeLine(pts[4], pts[5]),
        Part.Arc(pts[5], c3, pts[6]).toShape(),
        Part.makeLine(pts[6], pts[7]),
        Part.Arc(pts[7], c4, pts[0]).toShape(),
    ]
    wire = Part.Wire(edges)
    face = Part.Face(wire)
    return face.extrude(Vector(0, 0, h))


def cut_holes(shape, centers, radius, z0, h):
    """Subtract vertical cylindrical holes at list of (x, y) tuples."""
    cutters = [Part.makeCylinder(radius, h, Vector(x, y, z0)) for (x, y) in centers]
    if not cutters:
        return shape
    tool = cutters[0]
    for c in cutters[1:]:
        tool = tool.fuse(c)
    return shape.cut(tool)


def cut_rounded_slot(shape, x0, x1, y0, y1, z0, h, r=4.0):
    return shape.cut(rounded_rect_prism(x0, x1, y0, y1, z0, h, r=r))


def add_pcb_standoffs(shape, coords_xy, height=4.0, od=8.0, hole_d=2.6):
    """Fuse 3D-printed M2.5/M3 electronics standoff pads onto the top of a lower deck."""
    if not coords_xy:
        return shape
    s = shape
    for (x, y) in coords_xy:
        s = s.fuse(Part.makeCylinder(od / 2.0, height, Vector(x, y, LOWER_TOP_Z)))
    return cut_holes(s, coords_xy, hole_d / 2.0, LOWER_TOP_Z - 0.5, height + 1.0)


def safe_fillet(shape, radius, edge_filter=None):
    try:
        edges = shape.Edges if edge_filter is None else [e for e in shape.Edges if edge_filter(e)]
        if not edges:
            return shape
        return shape.makeFillet(radius, edges)
    except Exception:
        return shape


def make_tube_z(outer_x, outer_y, wall, z0, h, cx, cy, r_out=6.0):
    outer = rounded_rect_prism(cx - outer_x / 2, cx + outer_x / 2, cy - outer_y / 2, cy + outer_y / 2, z0, h, r=r_out)
    inner = rounded_rect_prism(
        cx - outer_x / 2 + wall,
        cx + outer_x / 2 - wall,
        cy - outer_y / 2 + wall,
        cy + outer_y / 2 - wall,
        z0 - 1.0,
        h + 2.0,
        r=max(1.0, r_out - wall),
    )
    return outer.cut(inner)


def add_part(doc, group, name, shape, color=(0.75, 0.78, 0.82), transparency=0):
    obj = doc.addObject("Part::Feature", name)
    obj.Shape = shape
    group.addObject(obj)
    if FreeCAD.GuiUp and hasattr(obj, "ViewObject"):
        obj.ViewObject.ShapeColor = color
        obj.ViewObject.Transparency = transparency
    return obj


# Shared standoff coordinates (connect Lower & Upper decks rigidly — clear of joiners & motors)
STANDOFF_XY = [
    (162.0, -86.0), (162.0, 86.0),
    (102.0, -86.0), (102.0, 86.0),
    (-68.0, -86.0), (-68.0, 86.0),
    (-196.0, -86.0), (-196.0, 86.0),
]

# Split joiner bolt pattern (straddling X = split_x = -20, X in [-48, +8] clear of motors & standoffs)
JOINER_BOLTS_XY = [
    (-40.0, -84.0), (-29.0, -84.0), (-11.0, -84.0), (0.0, -84.0),
    (-40.0, 84.0), (-29.0, 84.0), (-11.0, 84.0), (0.0, 84.0),
]

# Arm riser mounting bolts to upper front deck
ARM_RISER_BOLTS_XY = [
    (78.0, -56.0), (78.0, 56.0),
    (168.0, -56.0), (168.0, 56.0),
]

# Real SO-101 base_so101_v2 mounting holes (measured directly from assets/config/meshes/base_so101_v2.obj)
# Local frame: rear=(-13.84, +/-31.75), front=(+55.53, +/-27.78), 5.0 x 6.07 mm slotted M4 holes, flange seat Z=12.8 mm
SO101_CLAMP_SLOTS = [
    (91.2, -31.8), (91.2, 31.8),
    (160.5, -27.8), (160.5, 27.8),
]

# Cargo bin cradle mounting holes (flush outside tray wall Y = +/-93 mm)
BIN_CRADLE_BOLTS_XY = [
    (-170.0, -99.5), (-88.0, -99.5), (-6.0, -99.5),
    (-170.0, 99.5), (-88.0, 99.5), (-6.0, 99.5),
]

# Rear mast base flange bolts
MAST_FLANGE_BOLTS_XY = [
    (-223.0, -44.0), (-223.0, 44.0),
    (-201.0, -44.0), (-201.0, 44.0),
]

# Motor mount bracket bolts (shared between lower_deck_front & motor_mount_L/R)
def motor_mount_bolts(side):
    ax = P["wheel_axle_x"]
    return [
        (ax - 26.5, side * 82.0), (ax + 26.5, side * 82.0),
        (ax - 26.5, side * 56.0), (ax + 26.5, side * 56.0),
    ]


# =============================================================================
# 4. BUILD PRINTABLE PARTS
# =============================================================================
def build_lower_deck_front():
    s = rounded_rect_prism(P["split_x"], P["chassis_x_max"], -HALF_W, HALF_W, P["lower_deck_z"], P["lower_deck_t"], r=P["corner_r"])
    # Square off the mating split edge at X = split_x
    mate_fill = Part.makeBox(20.0, P["chassis_width"], P["lower_deck_t"], Vector(P["split_x"], -HALF_W, P["lower_deck_z"]))
    s = s.fuse(mate_fill)
    # Trim clean motor drop-wells so 37D motors (Z=21.5..58.5) clear lower deck (Z=28..33) with zero overlap
    ax = P["wheel_axle_x"]
    for side in (-1, 1):
        y_lo = 38.0 if side > 0 else -106.0
        y_hi = 106.0 if side > 0 else -38.0
        s = cut_rounded_slot(s, ax - 20.0, ax + 20.0, y_lo, y_hi, P["lower_deck_z"] - 1.0, P["lower_deck_t"] + 2.0, r=4.0)
    # Lightening / airflow slots (keep solid center for battery & motor mount ribs)
    s = cut_rounded_slot(s, 94.0, 134.0, -64.0, -18.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2, r=6.0)
    s = cut_rounded_slot(s, 94.0, 134.0, 18.0, 64.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2, r=6.0)
    # Motor bracket mounting holes (4x M4 per side, shared with motor_mount_L/R)
    mm_holes = motor_mount_bolts(1) + motor_mount_bolts(-1)
    # Front anti-tip skid mount holes
    antitip_holes = [(P["antitip_x"], -12.0), (P["antitip_x"], 12.0)]
    # Front bumper mount tabs (4x M4 horizontally? Put vertical flange holes at X=170)
    bumper_holes = [(172.0, -70.0), (172.0, -25.0), (172.0, 25.0), (172.0, 70.0)]
    all_holes = [h for h in STANDOFF_XY if h[0] >= P["split_x"]] + \
                [h for h in JOINER_BOLTS_XY if h[0] >= P["split_x"]] + \
                mm_holes + antitip_holes + bumper_holes
    s = cut_holes(s, all_holes, P["m4_clear_d"] / 2.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2)
    # Placeholder PCB standoff pads (4 mm tall, M2.5/M3 pilot holes; adjust coords once exact boards arrive)
    pcb_pads_front = [
        (-3.0, -41.0), (21.0, -41.0), (-3.0, -15.0), (21.0, -15.0),   # Fuse_PowerBus_Ref
        (-3.0, 13.0), (23.0, 13.0), (-3.0, 41.0), (23.0, 41.0),       # Buck_1_SO101_5V_Ref
        (39.0, -18.0), (67.0, -18.0), (39.0, 18.0), (67.0, 18.0),     # Buck_2_Pi5_5V_Ref (clear of motor mounts)
        (85.0, -13.0), (129.0, -13.0), (85.0, 13.0), (129.0, 13.0),   # ESP32_MotorDriver_Ref (clear of vents)
    ]
    s = add_pcb_standoffs(s, pcb_pads_front, height=4.0)
    return s.removeSplitter()


def build_lower_deck_rear():
    s = rounded_rect_prism(P["chassis_x_min"], P["split_x"], -HALF_W, HALF_W, P["lower_deck_z"], P["lower_deck_t"], r=P["corner_r"])
    mate_fill = Part.makeBox(20.0, P["chassis_width"], P["lower_deck_t"], Vector(P["split_x"] - 20.0, -HALF_W, P["lower_deck_z"]))
    s = s.fuse(mate_fill)
    # Airflow / weight-relief slots avoiding battery strap & caster zone
    s = cut_rounded_slot(s, -152.0, -90.0, -72.0, -34.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2, r=6.0)
    s = cut_rounded_slot(s, -152.0, -90.0, 34.0, 72.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2, r=6.0)
    # Battery Velcro strap slots (centered low at X = -70..+10, Y = +/-38)
    s = cut_rounded_slot(s, -72.0, -64.0, -42.0, 42.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2, r=2.0)
    s = cut_rounded_slot(s, -36.0, -28.0, -42.0, 42.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2, r=2.0)
    # Rear swivel caster 4-bolt pattern (32 x 32 mm square centered at caster_x, 0)
    cx = P["caster_x"]
    caster_holes = [(cx - 16, -16), (cx + 16, -16), (cx - 16, 16), (cx + 16, 16)]
    all_holes = [h for h in STANDOFF_XY if h[0] < P["split_x"]] + \
                [h for h in JOINER_BOLTS_XY if h[0] < P["split_x"]] + \
                caster_holes
    s = cut_holes(s, all_holes, P["m4_clear_d"] / 2.0, P["lower_deck_z"] - 1, P["lower_deck_t"] + 2)
    # Placeholder PCB standoff pads for Pi5_Or_Jetson_Ref (clear of rear caster holes)
    pcb_pads_rear = [(-173.0, -35.0), (-109.0, -35.0), (-173.0, 35.0), (-109.0, 35.0)]
    s = add_pcb_standoffs(s, pcb_pads_rear, height=4.0)
    return s.removeSplitter()


def build_upper_deck_front():
    s = rounded_rect_prism(P["split_x"], P["chassis_x_max"], -HALF_W, HALF_W, UPPER_BOT_Z, P["upper_deck_t"], r=P["corner_r"])
    mate_fill = Part.makeBox(20.0, P["chassis_width"], P["upper_deck_t"], Vector(P["split_x"], -HALF_W, UPPER_BOT_Z))
    s = s.fuse(mate_fill)
    # Cable pass-through slot behind SO-101 base (Waveshare servo harness drops right into bay)
    s = cut_rounded_slot(s, 36.0, 62.0, -28.0, 28.0, UPPER_BOT_Z - 1, P["upper_deck_t"] + 2, r=6.0)
    # E-stop 22 mm panel cutout (right side, offset out of arm arc)
    s = cut_holes(s, [(P["estop_x"], P["estop_y"])], 11.2, UPPER_BOT_Z - 1, P["upper_deck_t"] + 2)
    # Power toggle / voltmeter slot (left side)
    s = cut_rounded_slot(s, P["switch_x"] - 12.0, P["switch_x"] + 12.0, P["switch_y"] - 8.0, P["switch_y"] + 8.0, UPPER_BOT_Z - 1, P["upper_deck_t"] + 2, r=3.0)
    all_holes = [h for h in STANDOFF_XY if h[0] >= P["split_x"]] + \
                [h for h in JOINER_BOLTS_XY if h[0] >= P["split_x"]] + \
                ARM_RISER_BOLTS_XY + \
                SO101_CLAMP_SLOTS + \
                [h for h in BIN_CRADLE_BOLTS_XY if h[0] >= P["split_x"]]
    s = cut_holes(s, all_holes, P["m4_clear_d"] / 2.0, UPPER_BOT_Z - 1, P["upper_deck_t"] + 2)
    return s.removeSplitter()


def build_upper_deck_rear():
    s = rounded_rect_prism(P["chassis_x_min"], P["split_x"], -HALF_W, HALF_W, UPPER_BOT_Z, P["upper_deck_t"], r=P["corner_r"])
    mate_fill = Part.makeBox(20.0, P["chassis_width"], P["upper_deck_t"], Vector(P["split_x"] - 20.0, -HALF_W, UPPER_BOT_Z))
    s = s.fuse(mate_fill)
    # Rear cable grommet right inside mast footprint for LiDAR + camera USB/power cables
    s = cut_rounded_slot(s, P["mast_x"] - 10.0, P["mast_x"] + 10.0, -14.0, 14.0, UPPER_BOT_Z - 1, P["upper_deck_t"] + 2, r=5.0)
    # Access hatch slot under cargo bin so you can route compute cables cleanly
    s = cut_rounded_slot(s, -135.0, -85.0, -25.0, 25.0, UPPER_BOT_Z - 1, P["upper_deck_t"] + 2, r=8.0)
    all_holes = [h for h in STANDOFF_XY if h[0] < P["split_x"]] + \
                [h for h in JOINER_BOLTS_XY if h[0] < P["split_x"]] + \
                [h for h in BIN_CRADLE_BOLTS_XY if h[0] < P["split_x"]] + \
                MAST_FLANGE_BOLTS_XY
    s = cut_holes(s, all_holes, P["m4_clear_d"] / 2.0, UPPER_BOT_Z - 1, P["upper_deck_t"] + 2)
    return s.removeSplitter()


def build_joiner_plates():
    """Four splice plates (2 lower under-side, 2 upper under-side) joining Front & Rear decks at X=-20."""
    plates = []
    for y_center in (-84.0, 84.0):
        # Upper splice plate sits directly beneath upper deck (Z = 77..83), X in [-48, +8], 16 mm wide (5.25 mm gap to cradle holes)
        pu = rounded_rect_prism(-48.0, 8.0, y_center - 8.0, y_center + 8.0, UPPER_BOT_Z - 6.0, 6.0, r=4.0)
        pu = cut_holes(pu, [h for h in JOINER_BOLTS_XY if abs(h[1] - y_center) < 1.0], P["m4_clear_d"] / 2.0, UPPER_BOT_Z - 7.0, 8.0)
        plates.append(pu)
        # Lower splice plate sits directly on top of lower deck (Z = 33..38), X in [-48, +8], 16 mm wide
        pl = rounded_rect_prism(-48.0, 8.0, y_center - 8.0, y_center + 8.0, LOWER_TOP_Z, 5.0, r=4.0)
        pl = cut_holes(pl, [h for h in JOINER_BOLTS_XY if abs(h[1] - y_center) < 1.0], P["m4_clear_d"] / 2.0, LOWER_TOP_Z - 1.0, 7.0)
        plates.append(pl)
    out = plates[0]
    for p in plates[1:]:
        out = out.fuse(p)
    return out


def build_standoff_pillars():
    """6 hollow M4 structural standoff pillars between lower deck (Z=33) and upper deck (Z=83)."""
    solids = []
    r_out = P["standoff_od"] / 2.0
    for (x, y) in STANDOFF_XY:
        outer = Part.makeCylinder(r_out, P["bay_height"], Vector(x, y, LOWER_TOP_Z))
        # Wide flange collars at top and bottom for stiffness and FDM bed contact
        bot_f = Part.makeCylinder(r_out + 2.5, 4.0, Vector(x, y, LOWER_TOP_Z))
        top_f = Part.makeCylinder(r_out + 2.5, 4.0, Vector(x, y, UPPER_BOT_Z - 4.0))
        pillar = outer.fuse(bot_f).fuse(top_f)
        bore = Part.makeCylinder(P["m4_clear_d"] / 2.0, P["bay_height"] + 2.0, Vector(x, y, LOWER_TOP_Z - 1.0))
        solids.append(pillar.cut(bore))
    out = solids[0]
    for s in solids[1:]:
        out = out.fuse(s)
    return out


def build_motor_mount(side=1):
    """
    37D geared DC motor L-bracket bolted to lower deck top face (Z = 33).
    side = +1 (left, Y > 0), -1 (right, Y < 0).
    Motor face plate sits at Y = side * 98 mm; motor axis at X = 40, Z = 40?
    WAIT: Lower deck top is Z = 33, motor OD = 37 (R = 18.5), so axle at Z = 40 extends down to Z = 21.5
    -> Mount the motor INSIDE a wheel-side bracket cantilevered slightly outside Y = +/-105?
    Let's check! If axle Z = 40, deck top = 33, motor body bottom = 40 - 18.5 = 21.5 mm!
    OH!! GREAT CAD CATCH!!
    Two super clean fixes:
      - Motor sits INSIDE an open chassis cutout OR hangs slightly below the deck at Z = 21.5 (still 21.5 mm ground clearance!),
      - Actually hanging inside a clean L-bracket at Y = side * 98 mm (with axle Z = 40 mm, bottom of motor at Z = 21.5 mm, which is 21.5 mm ground clearance — super clean and gives awesome torque leverage with 80 mm wheels!).
      Let's make the L-bracket bolt FLAT onto the lower deck top (`Z = 33`) and wrap DOWN beside the chassis edge (`Y = side * 105`) to hold the motor face at `Y = side * 102` with `21.5 mm` clearance above the floor!
    """
    ax = P["wheel_axle_x"]
    az = WHEEL_CENTER_Z  # 40
    t = P["motor_mount_t"]
    # Vertical motor face plate at Y = +/- (105..111)
    y_in = 105.0 if side > 0 else -105.0 - t
    vert = rounded_rect_prism(ax - 26.0, ax + 26.0, y_in, y_in + t, 18.0, 44.0, r=6.0)
    # Wait: horizontal bolt flange reaches inward onto lower deck top (Z=33..39)
    if side > 0:
        flange = rounded_rect_prism(ax - 26.0, ax + 26.0, 46.0, 105.0 + t, LOWER_TOP_Z, t, r=5.0)
        # Cut slot to clear motor body hanging below top of flange!
        # Motor body spans Y in [38, 105], X in [ax-19, ax+19], Z in [21.5, 58.5]
        # So instead of solid deck-level flange under motor, build FRONT & REAR bolted gusset ears!
        flange_f = rounded_rect_prism(ax + 19.0, ax + 34.0, 48.0, 105.0 + t, LOWER_TOP_Z, t, r=3.0)
        flange_r = rounded_rect_prism(ax - 34.0, ax - 19.0, 48.0, 105.0 + t, LOWER_TOP_Z, t, r=3.0)
        rib_f = Part.makeBox(t, 36.0, 26.0, Vector(ax + 20.0, 72.0, LOWER_TOP_Z))
        rib_r = Part.makeBox(t, 36.0, 26.0, Vector(ax - 26.0, 72.0, LOWER_TOP_Z))
        s = vert.fuse(flange_f).fuse(flange_r).fuse(rib_f).fuse(rib_r)
        # Re-add top bridge plate connecting front & rear above motor (Z = 60..66)
        bridge = rounded_rect_prism(ax - 26.0, ax + 26.0, 72.0, 105.0 + t, 60.0, t, r=3.0)
        s = s.fuse(bridge)
    else:
        flange_f = rounded_rect_prism(ax + 19.0, ax + 34.0, -(105.0 + t), -48.0, LOWER_TOP_Z, t, r=3.0)
        flange_r = rounded_rect_prism(ax - 34.0, ax - 19.0, -(105.0 + t), -48.0, LOWER_TOP_Z, t, r=3.0)
        rib_f = Part.makeBox(t, 36.0, 26.0, Vector(ax + 20.0, -108.0, LOWER_TOP_Z))
        rib_r = Part.makeBox(t, 36.0, 26.0, Vector(ax - 26.0, -108.0, LOWER_TOP_Z))
        bridge = rounded_rect_prism(ax - 26.0, ax + 26.0, -(105.0 + t), -72.0, 60.0, t, r=3.0)
        s = vert.fuse(flange_f).fuse(flange_r).fuse(rib_f).fuse(rib_r).fuse(bridge)

    # Clear shaft bore (Ø14 mm boss clearance for 37D gearbox eccentric shaft!)
    bore = Part.makeCylinder(7.2, 20.0, Vector(ax, y_in - 5.0, az), Vector(0, 1, 0))
    s = s.cut(bore)
    # 6x M3 motor faceplate mounting holes (31 mm bolt circle for 37D)
    for k in range(6):
        ang = math.radians(k * 60.0)
        hx = ax + 15.5 * math.cos(ang)
        hz = az + 15.5 * math.sin(ang)
        s = s.cut(Part.makeCylinder(1.75, 20.0, Vector(hx, y_in - 5.0, hz), Vector(0, 1, 0)))
    # Lower deck M4 mount holes (exact match to lower_deck_front)
    s = cut_holes(s, motor_mount_bolts(side), P["m4_clear_d"] / 2.0, LOWER_TOP_Z - 1.0, t + 2.0)
    return s.removeSplitter()


def build_so101_riser():
    """Bolt-on mounting plate for the real SO-101 arm base (footprint X[-22.4,64.6], Y[-55.5,55.5] relative to arm_base_x)."""
    x0 = P["arm_base_x"] - 37.0   # 68.0
    x1 = P["arm_base_x"] + 75.0   # 180.0 -> flush with front deck edge
    yw = P["arm_riser_wid"] / 2.0 # 65.0
    s = rounded_rect_prism(x0, x1, -yw, yw, UPPER_TOP_Z, P["arm_riser_t"], r=8.0)
    # Shallow 2 mm pocket recess indicating exact seating pocket for base_so101_v2 (87.8 x 111.7 mm)
    pocket = rounded_rect_prism(P["arm_base_x"] - 23.0, P["arm_base_x"] + 65.0, -56.2, 56.2, UPPER_TOP_Z + P["arm_riser_t"] - 1.8, 3.0, r=4.0)
    s = s.cut(pocket)
    # Rear cable pass-through groove so Waveshare bus wire drops back neatly
    s = cut_rounded_slot(s, x0 - 1.0, x0 + 22.0, -18.0, 18.0, UPPER_TOP_Z - 1.0, P["arm_riser_t"] + 2.0, r=4.0)
    # 4 corner M4 bolts to upper deck
    s = cut_holes(s, ARM_RISER_BOLTS_XY, P["m4_clear_d"] / 2.0, UPPER_TOP_Z - 1.0, P["arm_riser_t"] + 2.0)
    # 4 real M4 mounting holes aligned to base_so101_v2 (91.2, +/-31.8) & (160.5, +/-27.8)
    s = cut_holes(s, SO101_CLAMP_SLOTS, P["m4_clear_d"] / 2.0, UPPER_TOP_Z - 1.0, P["arm_riser_t"] + 2.0)
    return s.removeSplitter()


def build_cargo_bin_cradle():
    """Side-mounted 150x150 square cradle bolted to EXISTING deck_upper_front holes (-6,+99.5), (0,+84), (102,+86), (162,+86)."""
    x0, x1 = -15.0, 145.0
    y0, y1 = 91.0, 251.0
    floor_t = 6.0
    # Outer cradle walls + solid 6 mm cantilevered support floor
    outer = rounded_rect_prism(x0, x1, y0, y1, UPPER_TOP_Z, P["bin_cradle_h"], r=10.0)
    inner = rounded_rect_prism(
        x0 + 5.0 - P["fdm_clear"],
        x1 - 5.0 + P["fdm_clear"],
        y0 + 5.0 - P["fdm_clear"],
        y1 - 5.0 + P["fdm_clear"],
        UPPER_TOP_Z + floor_t,
        P["bin_cradle_h"] + 2.0,
        r=8.0,
    )
    frame = outer.cut(inner)
    # Flush inner bolt ears aligned to EXISTING deck_upper_front holes: (0,+84), (102,+86), (162,+86)
    ear_bolts = [(0.0, 84.0), (102.0, 86.0), (162.0, 86.0)]
    for (bx, by) in ear_bolts:
        x_ear_lo = min(bx - 9.0, x1 - 12.0) if bx > x1 - 9.0 else bx - 9.0
        ear = rounded_rect_prism(x_ear_lo, bx + 9.0, by - 9.0, y0 + 5.0, UPPER_TOP_Z, floor_t, r=4.0)
        frame = frame.fuse(ear)
    # Hand-grab notch on outer side wall
    notch = rounded_rect_prism(38.0, 92.0, y1 - 8.0, y1 + 4.0, UPPER_TOP_Z + 10.0, P["bin_cradle_h"], r=5.0)
    frame = frame.cut(notch)
    # M4 clearance holes at all 4 existing deck_upper_front holes
    all_cradle_bolts = [(-6.0, 99.5)] + ear_bolts
    frame = cut_holes(frame, all_cradle_bolts, P["m4_clear_d"] / 2.0, UPPER_TOP_Z - 1.0, floor_t + 2.0)
    # Countersink (-6, +99.5) + Ø9 mm vertical wall scallop so M4 screw head + Allen key clear cleanly
    frame = cut_holes(frame, [(-6.0, 99.5)], 4.5, UPPER_TOP_Z + floor_t - 2.5, P["bin_cradle_h"])
    return frame.removeSplitter()


def build_cargo_bin_tray():
    """Side-mounted removable, washable 150x150 square baby cloth bin (150 x 150 x 82 mm, reachable at +90 deg SO-101 pan)."""
    x0, x1 = -10.0, 140.0
    y0, y1 = 96.0, 246.0
    z_base = UPPER_TOP_Z + 6.0
    tray_h = P["bin_height"] - 6.0
    w = P["bin_wall"]
    outer = rounded_rect_prism(x0, x1, y0, y1, z_base, tray_h, r=8.0)
    inner = rounded_rect_prism(x0 + w, x1 - w, y0 + w, y1 - w, z_base + P["bin_floor"], tray_h, r=6.0)
    tray = outer.cut(inner)
    # Rounded flared top lip for easy grabbing & funneling dropped cloths into the bin
    lip_out = rounded_rect_prism(x0 - 4.0, x1 + 4.0, y0 - 4.0, y1 + 4.0, z_base + tray_h - 5.0, 5.0, r=10.0)
    lip_in = rounded_rect_prism(x0 + w, x1 - w, y0 + w, y1 - w, z_base + tray_h - 6.0, 7.0, r=6.0)
    tray = tray.fuse(lip_out.cut(lip_in))
    # Drain/vent slots not added intentionally so damp/wet cloth moisture stays inside washable tray!
    return tray.removeSplitter()


def build_front_bumper():
    """Baby-safe rounded TPU bumper / EVA foam carrier mounted across the front chassis edge."""
    x_back = P["chassis_x_max"] - 14.0   # 166 overlap flange under front lower deck
    x_front = P["chassis_x_max"] + P["bumper_depth"]  # 198
    yw = HALF_W + 4.0                    # 109
    z0 = P["lower_deck_z"] - 4.0         # 24 mm (low enough to bump baseboards/toys gently)
    h = P["bumper_h"]                    # 34 mm (Z = 24..58)
    outer = rounded_rect_prism(P["chassis_x_max"], x_front, -yw, yw, z0, h, r=14.0)
    # Hollow shock-absorbing bumper channel (prints compliant in TPU or holds foam strip!)
    cavity = rounded_rect_prism(P["chassis_x_max"] + 3.0, x_front - 3.5, -yw + 6.0, yw - 6.0, z0 + 4.0, h - 8.0, r=10.0)
    bumper = outer.cut(cavity)
    # Mounting lip overlapping under the lower front deck
    lip = rounded_rect_prism(x_back, P["chassis_x_max"] + 1.0, -82.0, 82.0, P["lower_deck_z"] - 4.0, 4.0, r=4.0)
    bumper = bumper.fuse(lip)
    bumper = cut_holes(bumper, [(172.0, -70.0), (172.0, -25.0), (172.0, 25.0), (172.0, 70.0)],
                       P["m4_clear_d"] / 2.0, P["lower_deck_z"] - 5.0, 6.0)
    return bumper.removeSplitter()


def build_mast_lower():
    """Lower half of rear LiDAR/Camera mast (Z = 89..259, 170 mm tall -> fits 220x220 bed easily)."""
    mx = P["mast_x"]
    # Wide bolted base flange
    flange = rounded_rect_prism(mx - 18.0, mx + 18.0, -56.0, 56.0, MAST_BASE_Z, 8.0, r=6.0)
    # Hollow square cable-routing tower (36 x 46 mm outer, 4 mm wall)
    tower = make_tube_z(36.0, 46.0, 4.0, MAST_BASE_Z, P["mast_lower_h"], mx, 0.0, r_out=6.0)
    # Narrow 6 mm central side buttress gussets (X in [mx-3, mx+3]) so all 4 base flange bolts (mx+/-11) stay wide open from above!
    gusset_pts_l = [Vector(mx - 3, 23, MAST_BASE_Z + 8), Vector(mx - 3, 50, MAST_BASE_Z + 8), Vector(mx - 3, 23, MAST_BASE_Z + 74), Vector(mx - 3, 23, MAST_BASE_Z + 8)]
    gl = Part.Face(Part.makePolygon(gusset_pts_l)).extrude(Vector(6.0, 0, 0))
    gusset_pts_r = [Vector(mx - 3, -23, MAST_BASE_Z + 8), Vector(mx - 3, -50, MAST_BASE_Z + 8), Vector(mx - 3, -23, MAST_BASE_Z + 74), Vector(mx - 3, -23, MAST_BASE_Z + 8)]
    gr = Part.Face(Part.makePolygon(gusset_pts_r)).extrude(Vector(6.0, 0, 0))
    # Top mating flange collar for upper mast segment
    top_collar = make_tube_z(54.0, 62.0, 13.0, MAST_MID_Z - 8.0, 8.0, mx, 0.0, r_out=6.0)
    s = flange.fuse(tower).fuse(gl).fuse(gr).fuse(top_collar)
    # Pass-through hole in base flange aligned to upper rear deck grommet
    s = cut_rounded_slot(s, mx - 10.0, mx + 10.0, -14.0, 14.0, MAST_BASE_Z - 1.0, 10.0, r=4.0)
    # Flange bolts (4x M4)
    s = cut_holes(s, MAST_FLANGE_BOLTS_XY, P["m4_clear_d"] / 2.0, MAST_BASE_Z - 1.0, 10.0)
    # Mid-joint collar bolts (4x M4)
    mid_bolts = [(mx - 20, -24), (mx - 20, 24), (mx + 20, -24), (mx + 20, 24)]
    s = cut_holes(s, mid_bolts, P["m4_clear_d"] / 2.0, MAST_MID_Z - 9.0, 10.0)
    return s.removeSplitter()


def build_mast_upper():
    """Upper half of rear LiDAR/Camera mast (Z = 259..395, 136 mm tall -> fits 220x220 bed easily)."""
    mx = P["mast_x"]
    bot_collar = make_tube_z(54.0, 62.0, 13.0, MAST_MID_Z, 8.0, mx, 0.0, r_out=6.0)
    tower = make_tube_z(36.0, 46.0, 4.0, MAST_MID_Z, P["mast_upper_h"], mx, 0.0, r_out=6.0)
    top_collar = make_tube_z(58.0, 58.0, 15.0, MAST_TOP_Z - 8.0, 8.0, mx, 0.0, r_out=6.0)
    # Internal spigot sleeve hint omitted so cables run straight up cleanly
    s = bot_collar.fuse(tower).fuse(top_collar)
    mid_bolts = [(mx - 20, -24), (mx - 20, 24), (mx + 20, -24), (mx + 20, 24)]
    s = cut_holes(s, mid_bolts, P["m4_clear_d"] / 2.0, MAST_MID_Z - 1.0, 10.0)
    top_bolts = [(mx - 22, -22), (mx - 22, 22), (mx + 22, -22), (mx + 22, 22)]
    s = cut_holes(s, top_bolts, P["m4_clear_d"] / 2.0, MAST_TOP_Z - 9.0, 10.0)
    # Camera bracket mounting holes on LEFT side face (Y = +23 mm, Z = 352..372 mm)
    for hz in (344.0, 368.0):
        s = s.cut(Part.makeCylinder(P["m4_clear_d"] / 2.0, 16.0, Vector(mx, 14.0, hz), Vector(0, 1, 0)))
    # Option A: 14 x 18 mm arched cable entry slot on LEFT face (Y = +19..+23) below camera_mast_bracket (Z = 310..328)
    slot_cyl_bot = Part.makeCylinder(7.0, 12.0, Vector(mx, 15.0, 317.0), Vector(0, 1, 0))
    slot_cyl_top = Part.makeCylinder(7.0, 12.0, Vector(mx, 15.0, 321.0), Vector(0, 1, 0))
    slot_mid = Part.makeBox(14.0, 12.0, 4.0, Vector(mx - 7.0, 15.0, 317.0))
    s = s.cut(slot_cyl_bot.fuse(slot_cyl_top).fuse(slot_mid))
    return s.removeSplitter()


def build_lidar_plate():
    """Top 360° LiDAR mounting plate (RPLIDAR C1 / A1 / LD19 multi-pattern slots)."""
    mx = P["mast_x"]
    half = P["lidar_plate_size"] / 2.0
    t = P["lidar_plate_t"]
    s = rounded_rect_prism(mx - half, mx + half, -half, half, MAST_TOP_Z, t, r=12.0)
    # Center wire exit hole
    s = cut_holes(s, [(mx, 0.0)], 11.0, MAST_TOP_Z - 1.0, t + 2.0)
    # 4 mast collar mount bolts
    top_bolts = [(mx - 22, -22), (mx - 22, 22), (mx + 22, -22), (mx + 22, 22)]
    s = cut_holes(s, top_bolts, P["m4_clear_d"] / 2.0, MAST_TOP_Z - 1.0, t + 2.0)
    # Generic M3 LiDAR mounting slots (covers RPLIDAR A1/C1 & LD19 hole patterns)
    for sy in (-1, 1):
        s = cut_rounded_slot(s, mx - 30.0, mx + 30.0, sy * 28.0 - 1.8, sy * 28.0 + 1.8, MAST_TOP_Z - 1.0, t + 2.0, r=1.5)
    for sx in (-1, 1):
        s = cut_rounded_slot(s, mx + sx * 28.0 - 1.8, mx + sx * 28.0 + 1.8, -22.0, 22.0, MAST_TOP_Z - 1.0, t + 2.0, r=1.5)
    return s.removeSplitter()


def build_camera_bracket():
    """Offset forward-angled mast camera bracket (Y = +23 -> +70, tilted 34° down toward pickup zone)."""
    mx = P["mast_x"]
    # Vertical mast clamp face bolted onto left side of upper mast (Y = 23..29)
    clamp = rounded_rect_prism(mx - 14.0, mx + 14.0, 23.0, 29.0, 336.0, 42.0, r=4.0)
    # Offset arm reaching forward (+X) and slightly left (+Y) so camera sees cleanly over cargo bin
    arm = rounded_rect_prism(mx - 8.0, mx + 46.0, 23.0, P["cam_y"] + 16.0, 354.0, 10.0, r=4.0)
    s = clamp.fuse(arm)
    # Tilted mounting plate for camera PCB/body at front tip
    cam_plate = Part.makeBox(8.0, 48.0, 30.0, Vector(-4.0, -24.0, -15.0))
    cam_plate.Placement = Placement(Vector(mx + 50.0, P["cam_y"], P["cam_z"] - 4.0), Rotation(Vector(0, 1, 0), P["cam_tilt_deg"]))
    s = s.fuse(cam_plate)
    # Rear screw-head / thumb-knob clearance pocket behind tilted plate (keeps arm clear of 1/4"-20 head)
    rear_clear = Part.makeCylinder(8.2, 22.0, Vector(-26.0, 0.0, 0.0), Vector(1, 0, 0))
    rear_clear.Placement = Placement(Vector(mx + 50.0, P["cam_y"], P["cam_z"] - 4.0), Rotation(Vector(0, 1, 0), P["cam_tilt_deg"]))
    s = s.cut(rear_clear)
    # 2x M4 side bolts through mast clamp (aligned with mast_upper holes at Z=344, 368)
    for hz in (344.0, 368.0):
        s = s.cut(Part.makeCylinder(P["m4_clear_d"] / 2.0, 14.0, Vector(mx, 20.0, hz), Vector(0, 1, 0)))
    # 1/4"-20 camera mounting hole on tilted face
    cam_hole = Part.makeCylinder(3.3, 24.0, Vector(-12.0, 0.0, 0.0), Vector(1, 0, 0))
    cam_hole.Placement = Placement(Vector(mx + 50.0, P["cam_y"], P["cam_z"] - 4.0), Rotation(Vector(0, 1, 0), P["cam_tilt_deg"]))
    s = s.cut(cam_hole)
    return s.removeSplitter()


def make_shcs(head_r, head_h, shank_r, shank_len, origin, axis_dir=Vector(0, 0, -1)):
    """Socket-head cap screw oriented so seating face is at origin and shank goes along axis_dir."""
    # Build along +Z (seating face at z=0: head z in [-head_h, 0], shank z in [0, shank_len])
    head = Part.makeCylinder(head_r, head_h, Vector(0, 0, -head_h))
    shank = Part.makeCylinder(shank_r, shank_len, Vector(0, 0, 0))
    bolt = head.fuse(shank)
    # Rotate +Z to axis_dir
    d = Vector(axis_dir).normalize()
    rot = Rotation(Vector(0, 0, 1), d)
    bolt.Placement = Placement(Vector(origin), rot)
    return bolt


def make_hex_nut(across_flats, thickness, origin, axis_dir=Vector(0, 0, 1)):
    """Hex nut with bottom face at origin extending along axis_dir."""
    r_circ = across_flats / math.sqrt(3.0)
    pts = [Vector(r_circ * math.cos(math.radians(60 * k)), r_circ * math.sin(math.radians(60 * k)), 0.0) for k in range(6)]
    pts.append(pts[0])
    nut = Part.Face(Part.makePolygon(pts)).extrude(Vector(0, 0, thickness))
    hole = Part.makeCylinder(r_circ * 0.45, thickness + 2.0, Vector(0, 0, -1.0))
    nut = nut.cut(hole)
    rot = Rotation(Vector(0, 0, 1), Vector(axis_dir).normalize())
    nut.Placement = Placement(Vector(origin), rot)
    return nut


def fuse_all(shapes):
    out = shapes[0]
    for s in shapes[1:]:
        out = out.fuse(s)
    return out


def build_fastener_refs():
    """Visual 3D fasteners (SHCS bolts, hex nuts, camera 1/4"-20 thumbscrew) — NOT printable STLs."""
    mx = P["mast_x"]
    steel = (0.82, 0.85, 0.90)
    nut_col = (0.64, 0.68, 0.74)
    cam_screw_col = (0.82, 0.22, 0.18)

    # 1. Camera bracket <-> mast_upper: 2x M4x16 SHCS (head outside Y=+29, shank toward -Y into mast) + 2x M4 hex nuts inside mast wall (Y=+19)
    cam_mast_bolts = []
    cam_mast_nuts = []
    for hz in (344.0, 368.0):
        cam_mast_bolts.append(make_shcs(3.5, 4.0, 2.0, 16.0, Vector(mx, 29.0, hz), Vector(0, -1, 0)))
        cam_mast_nuts.append(make_hex_nut(7.0, 3.2, Vector(mx, 19.0, hz), Vector(0, -1, 0)))

    # 2. Camera 1/4"-20 thumbscrew through tilted plate (head behind plate at local X=-4, shank forward into camera)
    cam_rot = Rotation(Vector(0, 1, 0), P["cam_tilt_deg"])
    cam_origin = Vector(mx + 50.0, P["cam_y"], P["cam_z"] - 4.0)
    thumb_head = Part.makeCylinder(7.2, 6.0, Vector(-10.0, 0.0, 0.0), Vector(1, 0, 0))
    thumb_shank = Part.makeCylinder(3.175, 16.0, Vector(-4.0, 0.0, 0.0), Vector(1, 0, 0))
    cam_thumb = thumb_head.fuse(thumb_shank)
    cam_thumb.Placement = Placement(cam_origin, cam_rot)

    # 3. Mast base flange (4x M4x16 downward through flange Z=97)
    mast_bolts = [make_shcs(3.5, 4.0, 2.0, 18.0, Vector(x, y, MAST_BASE_Z + 8.0), Vector(0, 0, -1)) for (x, y) in MAST_FLANGE_BOLTS_XY]

    # 4. Mast mid-joint collar (4x M4x20 downward from Z=267 + nuts at Z=251)
    mid_xy = [(mx - 20, -24), (mx - 20, 24), (mx + 20, -24), (mx + 20, 24)]
    mast_mid_bolts = [make_shcs(3.5, 4.0, 2.0, 20.0, Vector(x, y, MAST_MID_Z + 8.0), Vector(0, 0, -1)) for (x, y) in mid_xy]
    mast_mid_nuts = [make_hex_nut(7.0, 3.2, Vector(x, y, MAST_MID_Z - 8.0), Vector(0, 0, -1)) for (x, y) in mid_xy]

    # 5. LiDAR plate top collar (4x M4x18 downward from Z=403)
    top_xy = [(mx - 22, -22), (mx - 22, 22), (mx + 22, -22), (mx + 22, 22)]
    lidar_bolts = [make_shcs(3.5, 4.0, 2.0, 18.0, Vector(x, y, MAST_TOP_Z + P["lidar_plate_t"]), Vector(0, 0, -1)) for (x, y) in top_xy]

    # 6. Deck standoff pillars (8x top M4x16 downward from Z=89 + 8x bottom M4x16 upward from Z=28)
    so_bolts = []
    for (x, y) in STANDOFF_XY:
        so_bolts.append(make_shcs(3.5, 4.0, 2.0, 16.0, Vector(x, y, UPPER_TOP_Z), Vector(0, 0, -1)))
        so_bolts.append(make_shcs(3.5, 4.0, 2.0, 16.0, Vector(x, y, P["lower_deck_z"]), Vector(0, 0, 1)))

    # 7. Split joiner plates (8 upper M4x14 downward + 8 lower M4x14 upward)
    jn_bolts = []
    for (x, y) in JOINER_BOLTS_XY:
        jn_bolts.append(make_shcs(3.5, 4.0, 2.0, 14.0, Vector(x, y, UPPER_TOP_Z), Vector(0, 0, -1)))
        jn_bolts.append(make_shcs(3.5, 4.0, 2.0, 14.0, Vector(x, y, P["lower_deck_z"]), Vector(0, 0, 1)))

    # 8. SO-101 riser corner bolts (4x M4x18) + real base through-bolts (4x M4x30 seated on base flange Z=97+12.8 -> nuts under upper deck Z=83)
    riser_bolts = [make_shcs(3.5, 4.0, 2.0, 18.0, Vector(x, y, UPPER_TOP_Z + P["arm_riser_t"]), Vector(0, 0, -1)) for (x, y) in ARM_RISER_BOLTS_XY]
    arm_base_bolts = [make_shcs(3.5, 4.0, 2.0, 32.0, Vector(x, y, ARM_Z + 12.8), Vector(0, 0, -1)) for (x, y) in SO101_CLAMP_SLOTS]
    arm_base_nuts = [make_hex_nut(7.0, 3.2, Vector(x, y, UPPER_BOT_Z), Vector(0, 0, -1)) for (x, y) in SO101_CLAMP_SLOTS]

    # 9. Cargo bin cradle bolts (6x M4x14)
    cradle_bolts = [make_shcs(3.5, 4.0, 2.0, 14.0, Vector(x, y, UPPER_TOP_Z + 5.0), Vector(0, 0, -1)) for (x, y) in BIN_CRADLE_BOLTS_XY]

    # 10. Motor mount deck bolts (8x M4x14 upward from lower deck bottom) + 37D faceplate M3 screws (6 per side)
    mm_deck_bolts = []
    mm_face_bolts = []
    ax = P["wheel_axle_x"]
    for side in (-1, 1):
        for (x, y) in motor_mount_bolts(side):
            mm_deck_bolts.append(make_shcs(3.5, 4.0, 2.0, 14.0, Vector(x, y, P["lower_deck_z"]), Vector(0, 0, 1)))
        y_face = side * (105.0 + P["motor_mount_t"])
        for k in range(6):
            ang = math.radians(k * 60.0)
            hx = ax + 15.5 * math.cos(ang)
            hz = WHEEL_CENTER_Z + 15.5 * math.sin(ang)
            mm_face_bolts.append(make_shcs(2.75, 3.0, 1.5, 10.0, Vector(hx, y_face, hz), Vector(0, -side, 0)))

    # 11. Front bumper bolts (4x M4x14 upward from Z=24) & rear swivel caster (4x M4x12 upward from Z=24)
    bmp_bolts = [make_shcs(3.5, 4.0, 2.0, 14.0, Vector(x, y, P["lower_deck_z"] - 4.0), Vector(0, 0, 1)) for (x, y) in [(172.0, -70.0), (172.0, -25.0), (172.0, 25.0), (172.0, 70.0)]]
    cx = P["caster_x"]
    cst_bolts = [make_shcs(3.5, 4.0, 2.0, 12.0, Vector(x, y, P["lower_deck_z"] - 4.0), Vector(0, 0, 1)) for (x, y) in [(cx - 16, -16), (cx + 16, -16), (cx - 16, 16), (cx + 16, 16)]]

    return [
        ("M4x16_Camera_Mast_Bolts", "[M4x16] Camera_Mast_Bolts (x2)", fuse_all(cam_mast_bolts), steel),
        ("M4_Camera_Mast_Nuts", "[M4 Nut] Camera_Mast_Nuts (x2)", fuse_all(cam_mast_nuts), nut_col),
        ("Q14_20_Camera_Tripod_Screw", "[1/4-20] Camera_Tripod_Screw (x1)", cam_thumb, cam_screw_col),
        ("M4x18_Mast_Base_Bolts", "[M4x18] Mast_Base_Bolts (x4)", fuse_all(mast_bolts), steel),
        ("M4x20_Mast_Mid_Bolts", "[M4x20] Mast_Mid_Bolts (x4)", fuse_all(mast_mid_bolts), steel),
        ("M4_Mast_Mid_Nuts", "[M4 Nut] Mast_Mid_Nuts (x4)", fuse_all(mast_mid_nuts), nut_col),
        ("M4x18_LiDAR_Plate_Bolts", "[M4x18] LiDAR_Plate_Bolts (x4)", fuse_all(lidar_bolts), steel),
        ("M4x16_Deck_Standoff_Bolts", "[M4x16] Deck_Standoff_Bolts (x16)", fuse_all(so_bolts), steel),
        ("M4x14_Deck_Joiner_Bolts", "[M4x14] Deck_Joiner_Bolts (x16)", fuse_all(jn_bolts), steel),
        ("M4x18_SO101_Riser_Bolts", "[M4x18] SO101_Riser_Corner_Bolts (x4)", fuse_all(riser_bolts), steel),
        ("M4x32_SO101_Base_Bolts", "[M4x32] SO101_Base_Bolts (x4)", fuse_all(arm_base_bolts), cam_screw_col),
        ("M4_SO101_Base_Nuts", "[M4 Nut] SO101_Base_Nuts (x4)", fuse_all(arm_base_nuts), nut_col),
        ("M4x14_Cargo_Cradle_Bolts", "[M4x14] Cargo_Cradle_Bolts (x6)", fuse_all(cradle_bolts), steel),
        ("M4x14_Motor_Deck_Bolts", "[M4x14] Motor_Deck_Bolts (x8)", fuse_all(mm_deck_bolts), steel),
        ("M3x10_Motor_Face_Bolts", "[M3x10] Motor_Face_Bolts (x12)", fuse_all(mm_face_bolts), steel),
        ("M4x14_Bumper_Bolts", "[M4x14] Bumper_Bolts (x4)", fuse_all(bmp_bolts), steel),
        ("M4x12_Caster_Bolts", "[M4x12] Rear_Caster_Bolts (x4)", fuse_all(cst_bolts), steel),
    ]


def add_hole_labels(doc, group):
    """Add 3D viewport text callouts naming every hole group with its screw-type prefix."""
    mx = P["mast_x"]
    labels = [
        ("Lbl_M4x32_SO101_Base", "M4x32 SO101 Base (x4 + nuts)", Vector(160.5, 46.0, ARM_Z + 22.0)),
        ("Lbl_M4x18_Riser_Corner", "M4x18 Riser Corner (x4)", Vector(170.0, -76.0, UPPER_TOP_Z + 18.0)),
        ("Lbl_M4x16_Cam_Mast", "M4x16 Cam Mast (x2 + nuts)", Vector(mx - 12.0, 48.0, 368.0)),
        ("Lbl_1_4_20_Cam_Tripod", "1/4-20 Cam Tripod (x1)", Vector(mx + 42.0, 82.0, 378.0)),
        ("Lbl_M4x18_LiDAR_Plate", "M4x18 LiDAR Plate (x4)", Vector(mx + 34.0, -56.0, MAST_TOP_Z + 22.0)),
        ("Lbl_M4x20_Mast_Mid", "M4x20 Mast Mid (x4 + nuts)", Vector(mx + 32.0, -48.0, MAST_MID_Z + 8.0)),
        ("Lbl_M4x18_Mast_Base", "M4x18 Mast Base (x4)", Vector(mx + 22.0, -68.0, MAST_BASE_Z + 18.0)),
        ("Lbl_M4x14_Cargo_Cradle", "M4x14 Cargo Cradle (x6)", Vector(-88.0, -118.0, UPPER_TOP_Z + 14.0)),
        ("Lbl_M4x16_Standoffs", "M4x16 Standoffs (x8 top / x8 bot)", Vector(102.0, -118.0, 62.0)),
        ("Lbl_M4x14_Joiner_Plates", "M4x14 Joiner Plates (x8 top / x8 bot)", Vector(-20.0, -118.0, 62.0)),
        ("Lbl_M4x14_Motor_Deck", "M4x14 Motor Deck (x8)", Vector(52.0, 108.0, 22.0)),
        ("Lbl_M3x10_Motor_Face", "M3x10 Motor Face (x12)", Vector(52.0, 128.0, 74.0)),
        ("Lbl_M4x14_Bumper", "M4x14 Bumper (x4)", Vector(196.0, 78.0, 18.0)),
        ("Lbl_M4x12_Caster", "M4x12 Caster (x4)", Vector(P["caster_x"], 38.0, 12.0)),
    ]
    for obj_name, text, pos in labels:
        ann = doc.addObject("App::Annotation", obj_name)
        ann.Label = text
        ann.LabelText = [text]
        ann.Position = pos
        group.addObject(ann)
        if FreeCAD.GuiUp and hasattr(ann, "ViewObject"):
            ann.ViewObject.TextColor = (0.08, 0.14, 0.24)
            ann.ViewObject.FontSize = 11
    return len(labels)


# =============================================================================
# 5. BUILD HARDWARE REFERENCE MODELS (non-printed visual envelopes)
# =============================================================================
def build_hardware_refs():
    refs = []

    # Drive wheels (2x Ø80 x 26 mm)
    for name, side in [("Wheel_Left", 1), ("Wheel_Right", -1)]:
        y0 = side * WHEEL_CENTER_Y - P["wheel_w"] / 2.0
        tire = Part.makeCylinder(P["wheel_d"] / 2.0, P["wheel_w"], Vector(P["wheel_axle_x"], y0, WHEEL_CENTER_Z), Vector(0, 1, 0))
        rim = Part.makeCylinder(P["wheel_d"] / 2.0 - 9.0, P["wheel_w"] + 2.0, Vector(P["wheel_axle_x"], y0 - 1.0, WHEEL_CENTER_Z), Vector(0, 1, 0))
        refs.append((name + "_Tire", tire.cut(rim), (0.14, 0.15, 0.17), 0))
        hub = Part.makeCylinder(P["wheel_d"] / 2.0 - 9.0, P["wheel_w"] - 4.0, Vector(P["wheel_axle_x"], y0 + 2.0, WHEEL_CENTER_Z), Vector(0, 1, 0))
        refs.append((name + "_Hub", hub, (0.85, 0.38, 0.12), 0))

    # 37D Geared DC Motors + quadrature encoder caps
    for name, side in [("Motor_37D_Left", 1), ("Motor_37D_Right", -1)]:
        y_start = side * 105.0
        dir_y = Vector(0, -side, 0)
        body = Part.makeCylinder(P["motor_d"] / 2.0, P["motor_len"], Vector(P["wheel_axle_x"], y_start, WHEEL_CENTER_Z), dir_y)
        shaft = Part.makeCylinder(3.0, 28.0, Vector(P["wheel_axle_x"], side * 105.0, WHEEL_CENTER_Z), Vector(0, side, 0))
        refs.append((name, body.fuse(shaft), (0.62, 0.65, 0.70), 0))

    # Rear swivel caster
    caster_plate = rounded_rect_prism(P["caster_x"] - 22, P["caster_x"] + 22, -22, 22, P["lower_deck_z"] - 4.0, 4.0, r=4.0)
    caster_fork = Part.makeBox(20.0, 18.0, 14.0, Vector(P["caster_x"] - 18.0, -9.0, 10.0))
    caster_wheel = Part.makeCylinder(12.0, 12.0, Vector(P["caster_x"] - 12.0, -6.0, 12.0), Vector(0, 1, 0))
    refs.append(("Rear_Swivel_Caster", caster_plate.fuse(caster_fork).fuse(caster_wheel), (0.28, 0.30, 0.34), 0))

    # Front safety anti-tip ball caster (3 mm off floor)
    at_housing = Part.makeCylinder(10.0, 14.0, Vector(P["antitip_x"], 0.0, P["lower_deck_z"] - 14.0))
    at_ball = Part.makeSphere(8.0, Vector(P["antitip_x"], 0.0, P["antitip_clearance"] + 8.0))
    refs.append(("Front_AntiTip_Skid", at_housing.fuse(at_ball), (0.45, 0.48, 0.52), 0))

    # 3S/4S LiFePO4 battery pack (centered low in electronics bay for low CG)
    batt = rounded_rect_prism(-95.0, -15.0, -52.0, 52.0, LOWER_TOP_Z + 1.0, 42.0, r=5.0)
    refs.append(("Battery_3S_LiFePO4_Ref", batt, (0.12, 0.42, 0.78), 0))

    # Fuse + WAGO power bus block (between battery and motors, right side)
    fuse_bus = rounded_rect_prism(-8.0, 26.0, -50.0, -10.0, LOWER_TOP_Z + 4.0, 20.0, r=3.0)
    refs.append(("Fuse_PowerBus_Ref", fuse_bus, (0.85, 0.25, 0.18), 0))

    # Buck Converter #1 (5V 8-10A for SO-101 arm, between battery and motors, left side)
    buck1 = rounded_rect_prism(-8.0, 28.0, 8.0, 48.0, LOWER_TOP_Z + 4.0, 20.0, r=3.0)
    refs.append(("Buck_1_SO101_5V_Ref", buck1, (0.90, 0.58, 0.12), 0))

    # Buck Converter #2 (5V 5A for Raspberry Pi 5, centered between left/right 37D motors)
    buck2 = rounded_rect_prism(34.0, 72.0, -28.0, 28.0, LOWER_TOP_Z + 4.0, 18.0, r=3.0)
    refs.append(("Buck_2_Pi5_5V_Ref", buck2, (0.90, 0.72, 0.15), 0))

    # Motor driver + ESP32 controller PCB
    drv = rounded_rect_prism(80.0, 134.0, -34.0, 34.0, LOWER_TOP_Z + 4.0, 18.0, r=3.0)
    refs.append(("ESP32_MotorDriver_Ref", drv, (0.10, 0.52, 0.28), 0))

    # Raspberry Pi 5 / Jetson Orin Nano envelope (rear electronics bay)
    sbc = rounded_rect_prism(-180.0, -102.0, -42.0, 42.0, LOWER_TOP_Z + 4.0, 32.0, r=3.0)
    refs.append(("Pi5_Or_Jetson_Ref", sbc, (0.15, 0.58, 0.22), 0))

    # E-Stop red mushroom button (offset right side)
    es_base = Part.makeCylinder(14.0, 10.0, Vector(P["estop_x"], P["estop_y"], UPPER_TOP_Z))
    es_cap = Part.makeCylinder(20.0, 12.0, Vector(P["estop_x"], P["estop_y"], UPPER_TOP_Z + 10.0))
    refs.append(("E_Stop_Switch", es_base.fuse(es_cap), (0.88, 0.12, 0.10), 0))

    # Power toggle + voltmeter bezel (offset left side)
    sw = rounded_rect_prism(P["switch_x"] - 14.0, P["switch_x"] + 14.0, P["switch_y"] - 10.0, P["switch_y"] + 10.0, UPPER_TOP_Z, 8.0, r=2.0)
    refs.append(("Power_Switch_Voltmeter", sw, (0.18, 0.20, 0.24), 0))

    # 2D LiDAR (RPLIDAR C1 / LD19 envelope at Z = 395+8..444, scan plane ~425 mm)
    lz = MAST_TOP_Z + P["lidar_plate_t"]
    lidar_base = rounded_rect_prism(P["mast_x"] - 28.0, P["mast_x"] + 28.0, -28.0, 28.0, lz, 20.0, r=6.0)
    lidar_turret = Part.makeCylinder(27.0, 22.0, Vector(P["mast_x"], 0.0, lz + 20.0))
    refs.append(("RPLIDAR_C1_Ref", lidar_base.fuse(lidar_turret), (0.12, 0.13, 0.16), 0))

    # Semi-transparent 360° LiDAR scan plane helper ring (verify zero arm/mast occlusion!)
    scan_outer = Part.makeCylinder(420.0, 1.5, Vector(P["mast_x"], 0.0, lz + 30.0))
    scan_inner = Part.makeCylinder(32.0, 3.0, Vector(P["mast_x"], 0.0, lz + 29.0))
    refs.append(("LiDAR_ScanPlane_Z433", scan_outer.cut(scan_inner), (0.12, 0.85, 0.65), 82))

    # Mast camera envelope (flush on front tilted face of bracket, tilted 34° down toward pickup zone)
    cam = Part.makeBox(26.0, 42.0, 24.0, Vector(4.5, -21.0, -12.0))
    lens = Part.makeCylinder(7.5, 10.0, Vector(30.5, 0.0, 0.0), Vector(1, 0, 0))
    cam_all = cam.fuse(lens)
    cam_all.Placement = Placement(Vector(P["mast_x"] + 50.0, P["cam_y"], P["cam_z"] - 4.0), Rotation(Vector(0, 1, 0), P["cam_tilt_deg"]))
    refs.append(("Mast_Camera_Ref", cam_all, (0.20, 0.24, 0.30), 0))

    # Floor pickup sweet-spot zone ring (190..300 mm ahead of shoulder at X = 105+38.8 = 143.8 mm)
    sx = P["arm_base_x"] + 38.8
    ring_out = Part.makeCylinder(300.0, 1.2, Vector(sx, 0.0, 0.0))
    ring_in = Part.makeCylinder(190.0, 2.0, Vector(sx, 0.0, -0.4))
    # Crop to forward +/-60 deg wedge
    wedge = Part.makeBox(400.0, 320.0, 4.0, Vector(sx + 100.0, -160.0, -1.0))
    refs.append(("Pickup_SweetSpot_Zone", ring_out.cut(ring_in).common(wedge), (0.20, 0.78, 0.32), 75))

    return refs


def import_so101_arm_meshes(doc, group):
    """Import real SO-101 .obj meshes from assets/config/meshes/ scaled m -> mm onto the riser plate."""
    mesh_files = [
        ("SO101_base", "base_so101_v2.obj", (0.94, 0.52, 0.16)),
        ("SO101_base_motor_holder", "base_motor_holder_so101_v1.obj", (0.94, 0.52, 0.16)),
        ("SO101_waveshare_plate", "waveshare_mounting_plate_so101_v2.obj", (0.18, 0.20, 0.24)),
        ("SO101_rotation_pitch", "rotation_pitch_so101_v1.obj", (0.94, 0.52, 0.16)),
        ("SO101_motor_holder_base", "motor_holder_so101_base_v1.obj", (0.94, 0.52, 0.16)),
        ("SO101_upper_arm", "upper_arm_so101_v1.obj", (0.94, 0.52, 0.16)),
        ("SO101_under_arm", "under_arm_so101_v1.obj", (0.94, 0.52, 0.16)),
        ("SO101_motor_holder_wrist", "motor_holder_so101_wrist_v1.obj", (0.94, 0.52, 0.16)),
        ("SO101_wrist_roll_pitch", "wrist_roll_pitch_so101_v2.obj", (0.94, 0.52, 0.16)),
        ("SO101_wrist_roll_follower", "wrist_roll_follower_so101_v1.obj", (0.94, 0.52, 0.16)),
        ("SO101_moving_jaw", "moving_jaw_so101_v1.obj", (0.92, 0.92, 0.94)),
        ("SO101_servo_0", "sts3215_03a_v1.obj", (0.12, 0.12, 0.14)),
        ("SO101_servo_1", "sts3215_03a_v1_1.obj", (0.12, 0.12, 0.14)),
        ("SO101_servo_2", "sts3215_03a_v1_2.obj", (0.12, 0.12, 0.14)),
        ("SO101_servo_3", "sts3215_03a_v1_3.obj", (0.12, 0.12, 0.14)),
        ("SO101_servo_4", "sts3215_03a_v1_4.obj", (0.12, 0.12, 0.14)),
        ("SO101_servo_no_horn", "sts3215_03a_no_horn_v1.obj", (0.12, 0.12, 0.14)),
    ]
    imported = 0
    for obj_name, fn, color in mesh_files:
        path = os.path.join(SO101_MESH_DIR, fn)
        if not os.path.isfile(path):
            continue
        m = Mesh.Mesh(path)
        mat = FreeCAD.Matrix()
        mat.scale(1000.0, 1000.0, 1000.0)
        m.transform(mat)
        m.Placement = Placement(Vector(P["arm_base_x"], 0.0, ARM_Z), Rotation())
        feat = doc.addObject("Mesh::Feature", obj_name)
        feat.Mesh = m
        group.addObject(feat)
        if FreeCAD.GuiUp and hasattr(feat, "ViewObject"):
            feat.ViewObject.ShapeColor = color
        imported += 1
    return imported


def create_params_spreadsheet(doc):
    try:
        ss = doc.addObject("Spreadsheet::Sheet", "Params")
        ss.set("A1", "Parameter")
        ss.set("B1", "Value_mm")
        ss.set("C1", "Notes")
        row = 2
        for k, v in P.items():
            ss.set(f"A{row}", k)
            ss.set(f"B{row}", str(v))
            ss.setAlias(f"B{row}", k)
            row += 1
        return ss
    except Exception as exc:
        print(f"Spreadsheet note: {exc}")
        return None


def export_stl_flat(shape, name, rotate_euler=(0, 0, 0), linear_deflection=0.15):
    """Export shape oriented flat at Z=0 centered on XY, checking 220x220 bed fit."""
    s = shape.copy()
    if any(abs(a) > 1e-6 for a in rotate_euler):
        rx, ry, rz = rotate_euler
        rot = Rotation(rz, ry, rx)  # FreeCAD Yaw(Z), Pitch(Y), Roll(X)
        s.Placement = Placement(Vector(0, 0, 0), rot).multiply(s.Placement)
    bb = s.BoundBox
    cx = (bb.XMin + bb.XMax) / 2.0
    cy = (bb.YMin + bb.YMax) / 2.0
    s.translate(Vector(-cx, -cy, -bb.ZMin))
    mesh = Mesh.Mesh(s.tessellate(linear_deflection))
    stl_path = os.path.join(STL_DIR, f"{name}.stl")
    mesh.write(stl_path)
    bb2 = s.BoundBox
    dims = [round(bb2.XLength, 1), round(bb2.YLength, 1), round(bb2.ZLength, 1)]
    fits_bed = (bb2.XLength <= P["bed_x"] and bb2.YLength <= P["bed_y"]) or (bb2.YLength <= P["bed_x"] and bb2.XLength <= P["bed_y"])
    vol_cm3 = round(s.Volume / 1000.0, 1)
    # Typical PLA+ 30% infill + 3-4 walls effective density ~0.58 g/cm3 (bulk PLA = 1.24 g/cm3)
    est_mass_g = round(vol_cm3 * 0.58, 1)
    return {
        "name": name,
        "stl": os.path.relpath(stl_path, WORKSPACE_ROOT),
        "print_dims_mm": dims,
        "fits_220x220": bool(fits_bed),
        "valid_brep": bool(s.isValid()),
        "volume_cm3": vol_cm3,
        "est_pla_mass_g": est_mass_g,
        "facets": int(mesh.CountFacets),
    }


# =============================================================================
# 6. MAIN BUILD
# =============================================================================
def main():
    doc = FreeCAD.newDocument("SO101_Mobile_Base")
    create_params_spreadsheet(doc)

    grp_print = doc.addObject("App::DocumentObjectGroup", "Printable_Parts")
    grp_hw = doc.addObject("App::DocumentObjectGroup", "Reference_Hardware")
    grp_fast = doc.addObject("App::DocumentObjectGroup", "Reference_Fasteners")
    grp_lbl = doc.addObject("App::DocumentObjectGroup", "Hole_Labels")
    grp_arm = doc.addObject("App::DocumentObjectGroup", "SO101_Arm_Ref")

    # (name, shape, rgb, print_rotation_euler_xyz, qty, note, stl_override_shape)
    joiner_full = build_joiner_plates()
    single_joiner = rounded_rect_prism(-48.0, 8.0, -8.0, 8.0, 0.0, 6.0, r=4.0)
    single_joiner = cut_holes(single_joiner, [(-40.0, 0.0), (-29.0, 0.0), (-11.0, 0.0), (0.0, 0.0)], P["m4_clear_d"] / 2.0, -1.0, 8.0)

    standoff_full = build_standoff_pillars()
    r_out = P["standoff_od"] / 2.0
    single_standoff = (
        Part.makeCylinder(r_out, P["bay_height"], Vector(0, 0, 0))
        .fuse(Part.makeCylinder(r_out + 2.5, 4.0, Vector(0, 0, 0)))
        .fuse(Part.makeCylinder(r_out + 2.5, 4.0, Vector(0, 0, P["bay_height"] - 4.0)))
        .cut(Part.makeCylinder(P["m4_clear_d"] / 2.0, P["bay_height"] + 2.0, Vector(0, 0, -1.0)))
    )

    red = (0.78, 0.14, 0.14)
    yellow = (0.95, 0.80, 0.12)
    printable_specs = [
        ("deck_lower_front", build_lower_deck_front(), red, (0, 0, 0), 1, "Flat on bed, 4 walls, 30% gyroid", None),
        ("deck_lower_rear", build_lower_deck_rear(), red, (0, 0, 0), 1, "Flat on bed, 4 walls, 30% gyroid", None),
        ("deck_upper_front", build_upper_deck_front(), red, (0, 0, 0), 1, "Flat on bed, 4 walls, 30% gyroid", None),
        ("deck_upper_rear", build_upper_deck_rear(), red, (0, 0, 0), 1, "Flat on bed, 4 walls, 30% gyroid", None),
        ("deck_joiner_plates", joiner_full, red, (0, 0, 0), 4, "Print qty 4 (2 upper, 2 lower splice plates), 100% infill", single_joiner),
        ("deck_standoff_pillars", standoff_full, red, (0, 0, 0), 8, "Print qty 8 hollow M4 pillars (50 mm tall), 4 walls, 40% infill", single_standoff),
        ("motor_mount_left", build_motor_mount(side=1), yellow, (0, 0, 0), 1, "PETG recommended, 4 walls, 40% infill", None),
        ("motor_mount_right", build_motor_mount(side=-1), yellow, (0, 0, 0), 1, "PETG recommended, 4 walls, 40% infill", None),
        ("so101_mounting_riser", build_so101_riser(), red, (0, 0, 0), 1, "Flat on bed, 4 walls, 40% infill", None),
        ("cargo_bin_cradle", build_cargo_bin_cradle(), red, (0, 0, 0), 1, "Flat on bed, 3 walls, 20% infill", None),
        ("cargo_bin_tray", build_cargo_bin_tray(), red, (0, 0, 0), 1, "Washable PETG/PLA+, 3 walls, 15% infill (or drop in food tray)", None),
        ("bumper_front", build_front_bumper(), yellow, (0, 0, 0), 1, "TPU 95A (15% gyroid) or print rigid + glue EVA foam strip", None),
        ("mast_lower", build_mast_lower(), red, (0, 0, 0), 1, "Upright on flange, 4 walls, 30% infill", None),
        ("mast_upper", build_mast_upper(), red, (0, 0, 0), 1, "Upright on collar, 4 walls, 30% infill", None),
        ("lidar_mount_plate", build_lidar_plate(), red, (0, 0, 0), 1, "Flat on bed, 3 walls, 30% infill", None),
        ("camera_mast_bracket", build_camera_bracket(), red, (0, 0, 0), 1, "Print side/flat, 4 walls, 30% infill", None),
    ]

    step_shapes = []
    manifest_parts = []
    for name, shp, color, rot_eul, qty, note, stl_override in printable_specs:
        add_part(doc, grp_print, name, shp, color=color)
        step_shapes.append(shp)
        stl_src = stl_override if stl_override is not None else shp
        info = export_stl_flat(stl_src, name, rotate_euler=rot_eul)
        info["qty"] = qty
        info["total_est_pla_mass_g"] = round(info["est_pla_mass_g"] * qty, 1)
        info["print_note"] = note
        manifest_parts.append(info)
        print(f"  [PRINT] {name:24s} qty={qty} dims={info['print_dims_mm']} valid={info['valid_brep']} fits220={info['fits_220x220']} vol={info['volume_cm3']}cm3 ~{info['total_est_pla_mass_g']}g")

    hw_refs = build_hardware_refs()
    for name, shp, color, transp in hw_refs:
        add_part(doc, grp_hw, name, shp, color=color, transparency=transp)
        if name not in ("LiDAR_ScanPlane_Z433", "Pickup_SweetSpot_Zone"):
            step_shapes.append(shp)

    fast_refs = build_fastener_refs()
    for name, label, shp, color in fast_refs:
        obj = add_part(doc, grp_fast, name, shp, color=color, transparency=0)
        obj.Label = label
        step_shapes.append(shp)
    n_labels = add_hole_labels(doc, grp_lbl)
    print(f"  [FASTENERS] Added {len(fast_refs)} prefixed fastener groups + {n_labels} 3D Hole_Labels")

    n_arm_meshes = import_so101_arm_meshes(doc, grp_arm)
    print(f"  [ARM] Imported {n_arm_meshes} real SO-101 meshes from {SO101_MESH_DIR}")

    doc.recompute()
    doc.saveAs(OUT_FCSTD)

    # Export neutral STEP of mobile base + hardware refs
    comp = Part.makeCompound(step_shapes)
    comp.exportStep(OUT_STEP)

    # Overall checks
    total_mass_g = round(sum(p["total_est_pla_mass_g"] for p in manifest_parts), 1)
    all_valid = all(p["valid_brep"] for p in manifest_parts)
    all_fit = all(p["fits_220x220"] for p in manifest_parts)
    # Approximate base bounding box (excluding scan plane & sweet-spot helper)
    bb = comp.BoundBox
    summary = {
        "fcstd": OUT_FCSTD,
        "step": OUT_STEP,
        "stl_count": len(manifest_parts),
        "so101_meshes_imported": n_arm_meshes,
        "all_breps_valid": all_valid,
        "all_stls_fit_220x220": all_fit,
        "total_est_printed_mass_g": total_mass_g,
        "mobile_base_bbox_mm": {
            "x_min": round(bb.XMin, 1), "x_max": round(bb.XMax, 1), "length": round(bb.XLength, 1),
            "y_min": round(bb.YMin, 1), "y_max": round(bb.YMax, 1), "width": round(bb.YLength, 1),
            "z_min": round(bb.ZMin, 1), "z_max": round(bb.ZMax, 1), "height": round(bb.ZLength, 1),
        },
        "params_mm": P,
        "parts": manifest_parts,
    }
    with open(OUT_MANIFEST, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== BUILD COMPLETE ===")
    print(f"FCStd : {OUT_FCSTD}")
    print(f"STEP  : {OUT_STEP}")
    print(f"All B-Reps valid : {all_valid}")
    print(f"All fit 220x220  : {all_fit}")
    print(f"Est. filament    : {total_mass_g} g (~{total_mass_g/1000.0:.2f} kg)")
    print(f"Base bbox (mm)   : {summary['mobile_base_bbox_mm']['length']} L x {summary['mobile_base_bbox_mm']['width']} W x {summary['mobile_base_bbox_mm']['height']} H")


if __name__ == "__main__" or True:
    main()
    sys.exit(0)
