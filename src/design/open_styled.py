"""
Open SO-101 Mobile Base in FreeCAD GUI with colors, transparency, visibility, and Isometric Fit-All.

Run:
    QT_QPA_PLATFORM=xcb /snap/bin/freecad /home/swami/Workspace/SO101_pick_and_place/design/open_styled.py

After it opens, press Ctrl+S once to save GuiDocument.xml (colors + camera view) into the .FCStd file.
"""
import os
import FreeCAD
import FreeCADGui

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/home/swami/Workspace/SO101_pick_and_place/design"
FCSTD = os.path.join(SCRIPT_DIR, "so101_mobile_base.FCStd")

for d_name in list(FreeCAD.listDocuments().keys()):
    if d_name.startswith("SO101_Mobile_Base"):
        FreeCAD.closeDocument(d_name)

doc = FreeCAD.openDocument(FCSTD)
FreeCAD.setActiveDocument(doc.Name)

RED = (0.78, 0.14, 0.14)
YELLOW = (0.95, 0.80, 0.12)
COLORS = {
    "deck_lower_front": RED,
    "deck_lower_rear": RED,
    "deck_upper_front": RED,
    "deck_upper_rear": RED,
    "deck_joiner_plates": RED,
    "deck_standoff_pillars": RED,
    "motor_mount_left": YELLOW,
    "motor_mount_right": YELLOW,
    "so101_mounting_riser": RED,
    "cargo_bin_cradle": RED,
    "cargo_bin_tray": RED,
    "bumper_front": YELLOW,
    "mast_lower": RED,
    "mast_upper": RED,
    "lidar_mount_plate": RED,
    "camera_mast_bracket": RED,
    "Wheel_Left_Tire": (0.14, 0.15, 0.17),
    "Wheel_Right_Tire": (0.14, 0.15, 0.17),
    "Wheel_Left_Hub": (0.85, 0.38, 0.12),
    "Wheel_Right_Hub": (0.85, 0.38, 0.12),
    "Motor_37D_Left": (0.62, 0.65, 0.70),
    "Motor_37D_Right": (0.62, 0.65, 0.70),
    "Rear_Swivel_Caster": (0.28, 0.30, 0.34),
    "Front_AntiTip_Skid": (0.45, 0.48, 0.52),
    "Battery_3S_LiFePO4_Ref": (0.12, 0.42, 0.78),
    "ESP32_MotorDriver_Ref": (0.10, 0.52, 0.28),
    "Pi5_Or_Jetson_Ref": (0.15, 0.58, 0.22),
    "E_Stop_Switch": (0.88, 0.12, 0.10),
    "Power_Switch_Voltmeter": (0.18, 0.20, 0.24),
    "RPLIDAR_C1_Ref": (0.12, 0.13, 0.16),
    "LiDAR_ScanPlane_Z433": (0.12, 0.85, 0.65),
    "Mast_Camera_Ref": (0.20, 0.24, 0.30),
    "Pickup_SweetSpot_Zone": (0.20, 0.78, 0.32),
    "M4x16_Camera_Mast_Bolts": (0.84, 0.87, 0.92),
    "M4_Camera_Mast_Nuts": (0.64, 0.68, 0.74),
    "Q14_20_Camera_Tripod_Screw": (0.88, 0.70, 0.22),
    "M4x32_SO101_Base_Bolts": (0.88, 0.70, 0.22),
    "M4_SO101_Base_Nuts": (0.64, 0.68, 0.74),
}

TRANS = {
    "LiDAR_ScanPlane_Z433": 82,
    "Pickup_SweetSpot_Zone": 75,
}

for obj in doc.Objects:
    vo = getattr(obj, "ViewObject", None)
    if vo is None:
        continue
    if hasattr(vo, "Visibility"):
        vo.Visibility = True
    if obj.Name in COLORS and hasattr(vo, "ShapeColor"):
        vo.ShapeColor = COLORS[obj.Name]
    elif obj.Name.startswith("SO101_servo") and hasattr(vo, "ShapeColor"):
        vo.ShapeColor = (0.12, 0.12, 0.14)
    elif obj.Name == "SO101_waveshare_plate" and hasattr(vo, "ShapeColor"):
        vo.ShapeColor = (0.18, 0.20, 0.24)
    elif obj.Name == "SO101_moving_jaw" and hasattr(vo, "ShapeColor"):
        vo.ShapeColor = (0.92, 0.92, 0.94)
    elif obj.Name.startswith("SO101_") and hasattr(vo, "ShapeColor"):
        vo.ShapeColor = (0.94, 0.52, 0.16)
    elif obj.Name.endswith("_Nuts") and hasattr(vo, "ShapeColor"):
        vo.ShapeColor = (0.64, 0.68, 0.74)
    elif obj.Name.endswith("_Bolts") and hasattr(vo, "ShapeColor"):
        vo.ShapeColor = (0.84, 0.87, 0.92)
    elif obj.Name.startswith("Lbl_"):
        if hasattr(vo, "TextColor"):
            vo.TextColor = (0.08, 0.14, 0.24)
        if hasattr(vo, "FontSize"):
            vo.FontSize = 11
    if obj.Name in TRANS and hasattr(vo, "Transparency"):
        vo.Transparency = TRANS[obj.Name]

doc.recompute()
try:
    gdoc = FreeCADGui.getDocument(doc.Name)
    view = gdoc.ActiveView
    if view is not None:
        view.viewIsometric()
        view.fitAll()
except Exception as exc:
    print("View note:", exc)

# Also save GuiDocument.xml immediately so future plain opens show colors & camera!
try:
    doc.save()
    print("Saved styled FCStd with GuiDocument.xml:", FCSTD)
except Exception as exc:
    print("Save note:", exc)
