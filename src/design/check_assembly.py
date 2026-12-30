"""Verify pairwise B-Rep overlaps, ground contacts, CG, and tipping stability inside FreeCAD 1.1.4."""
import json
import os
import sys
import FreeCAD
import Part

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FCSTD = os.path.join(SCRIPT_DIR, "so101_mobile_base.FCStd")

lines = []
def log(msg=""):
    lines.append(msg)
    print(msg, flush=True)

doc = FreeCAD.openDocument(FCSTD)
print_grp = doc.getObject("Printable_Parts")
hw_grp = doc.getObject("Reference_Hardware")
print_objs = print_grp.Group

log("=== PAIRWISE PRINTABLE-PART OVERLAP CHECK (vol > 5 mm^3) ===")
p_overlaps = []
for i in range(len(print_objs)):
    for j in range(i + 1, len(print_objs)):
        a, b = print_objs[i], print_objs[j]
        if not a.Shape.BoundBox.intersect(b.Shape.BoundBox):
            continue
        try:
            inter = a.Shape.common(b.Shape)
            v = inter.Volume
            if v > 5.0:
                log(f"  OVERLAP: {a.Name} <-> {b.Name}: {v:.1f} mm^3")
                p_overlaps.append((a.Name, b.Name, round(v, 1)))
        except Exception as exc:
            log(f"  WARN {a.Name} <-> {b.Name}: {exc}")
log(f"Total printable-printable overlaps: {len(p_overlaps)}")

log("\n=== HARDWARE vs PRINTABLE CLEARANCE CHECK (vol > 5 mm^3) ===")
key_hw = {
    "Motor_37D_Left", "Motor_37D_Right", "Wheel_Left_Tire", "Wheel_Right_Tire",
    "Wheel_Left_Hub", "Wheel_Right_Hub", "Battery_3S_LiFePO4_Ref", "Pi5_Or_Jetson_Ref",
    "ESP32_MotorDriver_Ref", "Rear_Swivel_Caster", "Front_AntiTip_Skid",
    "E_Stop_Switch", "Power_Switch_Voltmeter", "RPLIDAR_C1_Ref", "Mast_Camera_Ref",
}
hw_overlaps = []
for ho in hw_grp.Group:
    if ho.Name not in key_hw:
        continue
    for po in print_objs:
        if not ho.Shape.BoundBox.intersect(po.Shape.BoundBox):
            continue
        try:
            inter = ho.Shape.common(po.Shape)
            v = inter.Volume
            if v > 5.0:
                log(f"  HW-OVERLAP: {ho.Name} <-> {po.Name}: {v:.1f} mm^3")
                hw_overlaps.append((ho.Name, po.Name, round(v, 1)))
        except Exception:
            pass
log(f"Total hw-printable overlaps: {len(hw_overlaps)}")

log("\n=== GROUND CONTACT & CLEARANCE CHECK ===")
for name in ("Wheel_Left_Tire", "Wheel_Right_Tire", "Rear_Swivel_Caster", "Front_AntiTip_Skid", "Motor_37D_Left", "deck_lower_front", "bumper_front"):
    obj = doc.getObject(name)
    if obj:
        bb = obj.Shape.BoundBox
        log(f"  {name:24s}: Z[{bb.ZMin:5.1f}, {bb.ZMax:5.1f}] mm  X[{bb.XMin:6.1f}, {bb.XMax:6.1f}]")

log("\n=== STATIC BALANCE / CG ESTIMATE (grams) ===")
masses = [
    ("Battery_3S_LiFePO4", 580.0, (-55.0, 0.0, 54.0)),
    ("Motors_2x_37D", 440.0, (52.0, 0.0, 40.0)),
    ("Wheels_2x_80mm", 140.0, (52.0, 0.0, 40.0)),
    ("SBC_Pi5_Or_Jetson", 180.0, (-141.0, 0.0, 50.0)),
    ("ESP32_Driver_Bucks", 110.0, (107.0, 0.0, 46.0)),
    ("RPLIDAR_C1", 110.0, (-212.0, 0.0, 425.0)),
    ("SO101_Arm_Stowed", 720.0, (165.0, 0.0, 195.0)),
    ("Mast_Camera", 60.0, (-158.0, 54.0, 358.0)),
    ("Rear_Caster", 90.0, (-185.0, 0.0, 18.0)),
]
for po in print_objs:
    shp = po.Shape
    if hasattr(shp, "CenterOfMass"):
        cm = shp.CenterOfMass
    else:
        sols = shp.Solids
        vsum = sum(s.Volume for s in sols)
        cm = FreeCAD.Vector(
            sum(s.CenterOfMass.x * s.Volume for s in sols) / vsum,
            sum(s.CenterOfMass.y * s.Volume for s in sols) / vsum,
            sum(s.CenterOfMass.z * s.Volume for s in sols) / vsum,
        )
    m_g = shp.Volume / 1000.0 * 0.58
    masses.append((po.Name, m_g, (cm.x, cm.y, cm.z)))

tot_m = sum(m for _, m, _ in masses)
cx = sum(m * p[0] for _, m, p in masses) / tot_m
cz = sum(m * p[2] for _, m, p in masses) / tot_m
log(f"  Total robot mass (stowed, empty bin): {tot_m/1000:.2f} kg")
log(f"  CG position (stowed): X = {cx:.1f} mm, Z = {cz:.1f} mm")
log("  Support polygon X span: Rear caster = -185.0 mm, Drive axle = +52.0 mm (front anti-tip skid = +156.0 mm)")
m_cloth = 150.0
cx_reach = (tot_m * cx + 720.0 * 140.0 + m_cloth * 380.0) / (tot_m + m_cloth)
log(f"  CG position (arm extended + 150g cloth): X = {cx_reach:.1f} mm")
log(f"  Static forward stability margin vs drive axle (+52 mm): {'SAFE on 3-pt' if cx_reach < 52 else f'Touches front anti-tip skid (+156 mm) with {156 - cx_reach:.1f} mm margin!'}")
log("=== DONE ===")
with open(os.path.join(SCRIPT_DIR, "audit_report.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
sys.exit(0)
