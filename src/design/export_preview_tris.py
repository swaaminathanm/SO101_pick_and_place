"""Fast shaded 4-view assembly preview from FreeCAD .FCStd solids + real SO-101 .obj meshes (uses FreeCAD + PIL)."""
import math
import os
import sys
import FreeCAD
import Mesh

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FCSTD = os.path.join(SCRIPT_DIR, "so101_mobile_base.FCStd")
OUT_PNG = os.path.join(SCRIPT_DIR, "assembly_preview.png")

# Load meshes from FreeCAD document into plain triangle lists
doc = FreeCAD.openDocument(FCSTD)

COLORS = {
    "deck_lower_front": (70, 84, 104),
    "deck_lower_rear": (70, 84, 104),
    "deck_upper_front": (96, 114, 138),
    "deck_upper_rear": (96, 114, 138),
    "deck_joiner_plates": (52, 146, 162),
    "deck_standoff_pillars": (218, 184, 64),
    "motor_mount_left": (228, 118, 38),
    "motor_mount_right": (228, 118, 38),
    "so101_mounting_riser": (48, 162, 118),
    "cargo_bin_cradle": (62, 128, 186),
    "cargo_bin_tray": (198, 224, 240),
    "bumper_front": (244, 148, 32),
    "mast_lower": (112, 122, 136),
    "mast_upper": (112, 122, 136),
    "lidar_mount_plate": (52, 146, 162),
    "camera_mast_bracket": (52, 146, 162),
    "Wheel_Left_Tire": (38, 42, 48),
    "Wheel_Right_Tire": (38, 42, 48),
    "Wheel_Left_Hub": (220, 102, 32),
    "Wheel_Right_Hub": (220, 102, 32),
    "Motor_37D_Left": (160, 168, 180),
    "Motor_37D_Right": (160, 168, 180),
    "Rear_Swivel_Caster": (78, 82, 92),
    "Front_AntiTip_Skid": (120, 126, 138),
    "Battery_3S_LiFePO4_Ref": (34, 110, 200),
    "ESP32_MotorDriver_Ref": (28, 138, 72),
    "Pi5_Or_Jetson_Ref": (40, 152, 60),
    "E_Stop_Switch": (226, 34, 28),
    "Power_Switch_Voltmeter": (48, 52, 62),
    "RPLIDAR_C1_Ref": (34, 38, 46),
    "Mast_Camera_Ref": (56, 66, 82),
    "Pickup_SweetSpot_Zone": (60, 200, 90),
    "LiDAR_ScanPlane_Z433": (40, 210, 170),
}

# Dump compact triangle file for system python3 PIL rendering
OUT_DATA = os.path.join(SCRIPT_DIR, "_render_tris.json")
import json
tris = []
for grp_name in ("Printable_Parts", "Reference_Hardware", "SO101_Arm_Ref"):
    grp = doc.getObject(grp_name)
    for obj in grp.Group:
        if obj.Name == "LiDAR_ScanPlane_Z433":
            continue
        if obj.Name.startswith("SO101_servo"):
            col = (34, 36, 42)
        elif obj.Name == "SO101_waveshare_plate":
            col = (46, 52, 62)
        elif obj.Name == "SO101_moving_jaw":
            col = (232, 232, 236)
        elif obj.Name.startswith("SO101_"):
            col = (238, 132, 42)
        else:
            col = COLORS.get(obj.Name, (180, 180, 180))
        alpha = 0.25 if obj.Name == "Pickup_SweetSpot_Zone" else 1.0
        if hasattr(obj, "Shape") and obj.Shape:
            pts, fcs = obj.Shape.tessellate(1.8)
            for i0, i1, i2 in fcs:
                p0, p1, p2 = pts[i0], pts[i1], pts[i2]
                tris.append((
                    (round(p0.x, 1), round(p0.y, 1), round(p0.z, 1)),
                    (round(p1.x, 1), round(p1.y, 1), round(p1.z, 1)),
                    (round(p2.x, 1), round(p2.y, 1), round(p2.z, 1)),
                    col, alpha
                ))
        elif hasattr(obj, "Mesh") and obj.Mesh:
            # Subsample dense meshes lightly for speed? Keep full if < 6000 facets
            m = obj.Mesh
            step = max(1, m.CountFacets // 2500)
            for idx, f in enumerate(m.Facets):
                if idx % step != 0:
                    continue
                pts = f.Points
                tris.append((
                    (round(pts[0][0], 1), round(pts[0][1], 1), round(pts[0][2], 1)),
                    (round(pts[1][0], 1), round(pts[1][1], 1), round(pts[1][2], 1)),
                    (round(pts[2][0], 1), round(pts[2][1], 1), round(pts[2][2], 1)),
                    col, alpha
                ))

with open(OUT_DATA, "w") as f:
    json.dump(tris, f)
sys.exit(0)
