# SO-101 Mobile Manipulator Roadmap: Baby Cloth Diaper Tidy Bot

**North Star Goal:** Build a home mobile manipulator using your existing **SO-101 arm**, **joystick**, **3D printer**, and **GPU PC** that drives through your house rooms, finds **baby cloth diapers / burp cloths** on the floor, picks them up, carries them in a small onboard basket, and drops them into the **laundry basket**.

> **Why this is a great project:** Dry/lightly damp baby cloth diapers and burp cloths are lightweight (~50–150 g), crush-proof, and forgiving to pinch—you don't need millimeter precision like rigid objects. Plus, the whole task happens at **floor height**, so you don't need a complex vertical lift mechanism to succeed.

---

## 1. The Big Picture (What It Does & How It Works)

Instead of trying to train one giant AI brain to do everything, the robot is split into **three simple, reliable layers** that hand off to each other:

![SO-101 Mobile Manipulator: The Big Picture](big_picture_architecture.jpg)

### Compute Split (Keep the Robot Cheap & Light)

- **On the robot (ESP32 + Pi 5 / Jetson Orin Nano / spare laptop):** Drives wheels, reads encoders/IMU/LiDAR, runs **SLAM & Nav2** for safe driving, streams camera images.
- **On your GPU PC (over Wi-Fi):** Runs heavy AI inference—**cloth detection**, **ACT manipulation policy**, and optional **VLM / RL experiments**.

### Safety Notes for a Home With a Baby

- **Slow speed & soft bumper:** Cap max driving speed (e.g., `0.2–0.3 m/s`) and add a foam edge / bumper strip around the base.
- **Physical E-stop switch:** Big, easy-to-reach power kill switch on top of the chassis.
- **Wet/soiled cloth note:** Test with *dry/clean cloths* first. For real dirty cloth diapers, line the onboard cargo bin with a **removable, washable/waterproof tray or bag** so electronics stay protected and keep an eye on weight limits (heavy soaked items > 300 g will strain the SO-101 wrist).
- **Drop-off hack:** A **low-rim laundry basket** (or placing cloths into a floor-level mesh hamper / low chute) saves the SO-101 from having to lift high over a tall laundry rim.

---

## 2. Quick Robotics Glossary (Plain English)

You'll encounter these concepts step by step—no need to memorize them upfront:

- **Odometry:** Estimating *how far you moved and turned* by counting wheel encoder rotations (like a car's trip odometer). Great over short distances, drifts slightly over long ones.
- **SLAM (Simultaneous Localization and Mapping):** Building a 2D floorplan map of your house *while* figuring out where the robot is inside that map using the LiDAR + wheel odometry. Think of it as walking through a dark house with a flashlight and sketching the walls as you go.
- **Localization (AMCL):** Once the house map is already saved, matching live LiDAR scans to that map so the robot always knows "I'm in the bedroom doorway facing the crib."
- **Costmap:** A grid overlaid on your house map that marks walls, furniture, and a safety buffer ("inflation radius") so the robot plans paths without scraping corners.
- **Nav2:** The standard ROS 2 navigation toolbox that combines the map, localization, and costmap to plan a route from Room A to Room B and steer around unexpected obstacles (like a chair or toy).
- **URDF & `tf2`:** A digital blueprint of your robot's exact dimensions (**URDF**) and a live calculator (**`tf2`**) that tracks where every part is relative to every other part (`map → odom → base_link → so101_base → gripper → cameras`).
- **Visual Servoing:** Using camera detections to make tiny driving corrections ("the cloth is slightly to the left and 15 cm too far—turn left and creep forward until it's in the arm's reach zone").
- **ACT (Action Chunking with Transformers):** Your existing imitation-learning policy (`models/act.py`) that learns smooth arm picking/placing from demonstrations. Great for **deformable cloth** because you show it how to pinch & lift instead of writing fragile physics equations.
- **RL (Reinforcement Learning):** Training a policy by trial-and-error in simulation (Isaac Sim). Best saved for *later* upgrades (like smooth simultaneous driving + reaching) rather than raw vision-based cloth grasping.

---

## 3. Why ACT First (and Where RL Fits Later)

| Sub-Task | Approach | Why |
| :--- | :--- | :--- |
| **Driving room-to-room** | **SLAM + Nav2** | Reliable, zero training data, easy to debug in a real house. |
| **Lining up with a cloth** | **Visual Servoing** (simple proportional control) | Turns cloth pixel/3D position into simple `(turn, drive)` nudges—fast and transparent. |
| **Picking crumpled cloth off floor** | **ACT** *(real-world demos!)* | Cloth bends unpredictably—hard to simulate accurately for RL, risky to explore on real Feetech servos, but surprisingly easy to teach ACT with 40–60 quick real demos. |
| **Optional upgrade: smooth base + arm approach** | **RL** *(state-based in Isaac Sim)* | Great learning project once v1 works: low-dim `(target pose, joints, velocity)` transfers cleanly from sim to real. |
| **Optional upgrade: missed-grasp recovery** | **DAgger / Human-in-the-loop ACT** *(or small RL residual)* | Fix real failure cases (cloth slips, corner folds) by recording quick correction demos. |

---

## 4. What You Already Have (Starting Point)

- **Manipulation & Learning:** Working ACT codebase (`models/act.py`), domain randomization (`randomisation/`), and dataset tooling (`scripts/generate/generate_lerobot_dataset.py`).
- **Sim & Camera Skills:** Isaac Sim setup (`envs/constants.py`, `cameras/camera_rig.py`), camera calibration, and overhead PnP pose estimation (`scripts/other/estimate_overhead_camera_pose_pnp.py`).
- **Hardware & Teleop:** Built SO-101 arm, joystick IK teleop (`scripts/other/teleop_joystick_ik.py`), 3D printer, and GPU PC.

---

## 5. Step-by-Step Learn & Build Plan

### Phase 0: Architecture & Hardware Layout (1 weekend)

**What happens here:** Lock in the physical blueprint so everything you 3D-print and buy fits together on the first try.

**What to decide & do:**
- **Base drivetrain:** Pick **one**:
  - **Option A — 2WD Differential Drive + casters *(Recommended)***: Two geared DC motors with **quadrature encoders** + 1–2 swivel casters. Best on door thresholds, thin rugs, and for learning classic SLAM/Nav2.
  - **Option B — LeKiwi-style 3-Wheel Omni Base**: Open-source LeRobot 3D-printable design built for SO-101. Great for sideways alignment on smooth tile/hardwood, but slips more on rugs/thresholds.
- **Arm reach check:** Measure your SO-101 mounted low on the front edge—verify the gripper comfortably reaches the **floor** inside the `~0.19–0.30 m` sweet spot (`envs/constants.py`: `FULL_WORKSPACE_MAX_RADIUS = 0.260`).
- **Laundry target check:** Choose either a **low-rim laundry basket** (easiest) or an onboard **removable cargo bin** that you dump/unload at the laundry room (most useful: picks 2–4 cloths per trip).

> **Phase 0 Goal:** Have a finalized base style, rough chassis dimensions (fits SO-101 + battery + cargo bin + LiDAR), and a parts order list. You're done when you can sketch the top view and side view showing the arm touching the floor in front and the cargo bin within arm's reach behind/beside it.

---

### Phase 1: Joystick-Driven Mobile Base ("Hello, Wheels")

**What happens here:** Build the rolling robot chassis *without* worrying about AI, cameras, or SLAM yet. You'll prove the hardware, motors, battery, and joystick control work solidly in your actual house.

**What you'll learn:**
- **Differential-drive kinematics:** Converting `(forward speed, turn rate)` into left/right wheel speeds.
- **Closed-loop motor control:** Reading wheel encoders and using a simple **PID loop** so both wheels actually hit the commanded speed (even over a carpet edge or door threshold).
- **Safe power distribution:** Keeping noisy motor/servo power separate from your computer using proper buck converters, a fuse, and a physical E-stop switch.

**What you'll build:**
- Rigid base deck (plywood, acrylic, or 2020 extrusion) with 3D-printed motor mounts, wheel hubs, battery tray, foam bumper, and a front mounting plate for the SO-101 (don't even have to power the arm yet—just verify balance/weight!).
- Dual motor driver + **ESP32** microcontroller running motor PID & encoder counting, connected over USB serial to your onboard computer (Pi 5 / Jetson Orin Nano / spare laptop).
- Reuse your **joystick** to drive smoothly around the house.

> **Phase 1 Goal:** A sturdy, battery-powered rolling base you can drive into every room of your house with your joystick—crossing thresholds, turning smoothly on the spot, without tipping or brownouts, and with an instant E-stop.

---

### Phase 2: ROS 2 Spine, Digital Twin & Sensors

**What happens here:** Give the robot "senses" (wheel odometry, IMU, 2D LiDAR) and connect all parts into one software framework (**ROS 2**) so every sensor agrees on where it is sitting on the robot.

**What you'll learn:**
- **ROS 2 basics:** How small programs (*nodes*) talk to each other over *topics* (e.g., `/cmd_vel`, `/odom`, `/scan`), *services*, and *actions*.
- **URDF & `tf2`:** Putting your `so101_new_calib` arm model on top of your new base model so the computer always knows the exact 3D offset between wheels, LiDAR, cameras, and gripper (builds directly on your PnP work in `scripts/other/estimate_overhead_camera_pose_pnp.py`).
- **Odometry calibration:** Why 1 meter commanded ≠ 1 meter driven until you tune wheel radius and wheel spacing.

**What you'll build:**
- Mount a **2D LiDAR** (e.g., RPLIDAR C1/A1 or LD19) with a 3D-printed stand giving an unobstructed 360° view above the stowed arm, plus an **IMU** (e.g., BNO085) for better turning accuracy.
- Write/configure a tiny bridge node (or `ros2_control`) publishing wheel `/odom` and accepting `/cmd_vel`.
- Calibrate odometry (drive 1 m straight, spin 360°, measure real vs. reported error).
- View the live robot + LiDAR walls in **RViz2** while driving with your joystick.

> **Phase 2 Goal:** When you drive around a room with the joystick, RViz2 shows your 3D robot moving accurately and the red LiDAR dots stay glued to your real walls instead of smearing or rotating weirdly.

---

### Phase 3: Autonomous Room-to-Room Navigation (SLAM + Nav2)

**What happens here:** Teach the robot the layout of your house and let it drive itself safely from any room to the laundry basket—no joystick needed.

**What you'll learn:**
- **SLAM (`slam_toolbox`):** How the robot maps your house as you drive around once, and corrects small drift when it revisits a room (*loop closure*).
- **Localization (AMCL) & Costmaps:** How the robot recognizes where it is on the saved map and keeps a safety buffer around cribs, walls, and chairs.
- **Nav2:** How global path planning ("go through hallway") and local control ("steer around the toy blocking the doorway") work together.

**What you'll build:**
- Define a compact **stowed "driving" pose** for the SO-101 so it doesn't hit doorframes or shift the robot's balance while driving.
- Teleop through every room once with your joystick to generate and save your house map.
- Configure **Nav2** with your robot's real footprint (including stowed arm + cargo bin), slow speed limits, and obstacle avoidance.
- Save named waypoints (e.g., `nursery`, `living_room`, `bedroom`, `laundry_basket`).

> **Phase 3 Goal:** Click a room or the `laundry_basket` waypoint in RViz2 (with the arm safely stowed), and the robot autonomously navigates through doorways and around furniture to park cleanly at the destination.

---

### Phase 4: Spot, Align & Pick Baby Cloth Diapers (SO-101 + ACT)

**What happens here:** Connect your eyes (cameras) and your arm (SO-101 + ACT) so the robot spots a cloth diaper on the floor, creeps up to put it inside the arm's reach zone, picks it up, and drops it in the onboard cargo bin (or directly into the laundry basket).

**What you'll learn:**
- **Egocentric perception:** Switching from your old fixed overhead camera to **mast camera** (wide forward-down view to spot cloths) + **wrist camera** (close-up view for pinching the cloth).
- **Visual servoing:** Converting "cloth bounding box is at pixel `(u, v)`" into simple base nudge commands (`turn left`, `creep forward`) until the cloth lands right in the SO-101's pick zone.
- **Real-world ACT for deformable cloth:** Why collecting quick real demos (40–60 crumpled cloth pickups in varied lighting/folds) works better than struggling to simulate realistic soft cloth physics in Isaac Sim.

**What you'll build:**
- 3D-print a rigid **mast camera mount** looking down at the floor right in front of the arm, plus keep your existing **wrist camera**. *(Optional: use an RGB-D camera like RealSense D435i or OAK-D Lite later for easier 3D distance estimation.)*
- **Cloth detector** running on your GPU PC over Wi-Fi:
  - *Fastest v1:* Fine-tuned lightweight YOLO or open-vocabulary detector (e.g., YOLO-World / GroundingDINO) prompted for `"cloth"`, `"towel"`, `"diaper"`, `"rag"`.
- **Two-part pick-and-place ACT policy** (running on your GPU PC over Wi-Fi):
  - Collect ~40–60 real teleop episodes with your joystick/leader arm picking crumpled baby cloths in different positions/orientations on the floor and dropping them into the **onboard cargo bin** (using a washable liner tray).
  - *Tip:* Use your existing **bin/pipeline** structure (`models/act.py`)—just feed it `mast_cam + wrist_cam + arm joint angles`.
- **Unloading at the laundry basket:**
  - Simplest reliable v1: Park right next to a **low-rim laundry basket** and either (a) have ACT pick cloths back out of the cargo bin and drop them in, OR (b) use a simple **3D-printed servo dump/tilt flap** on the cargo bin! *(Option b is way faster and cooler mechanically, or do a direct "pick → carry in gripper → drop in basket" first!)*
- **Simple mission state machine:**
  1. Stow arm → **Nav2** drives to `nursery` / `living_room`
  2. Scan with mast camera → spin slowly in place if no cloth is seen
  3. **Visual servoing** creeps base forward until cloth is inside `~0.20–0.28 m` pick zone
  4. Stop base → run **ACT pick** → drop cloth into onboard cargo bin
  5. Repeat until bin has 2–3 cloths (or room is clear)
  6. Stow arm → **Nav2** drives to `laundry_basket` → unload cloths

> **Phase 4 Goal:** Place 1–3 baby cloth diapers on the floor in a room, press **Start**, and watch the robot autonomously find them, line up, pick them up with the SO-101, drive to the laundry room, and deposit them into the laundry basket with zero joystick input.

---

### Phase 5: Level-Up Upgrades (Learn Deeper Robotics & RL)

Once Phase 4 works end-to-end, pick whichever upgrade excites you most:

- **RL Whole-Body Approach (great RL learning project):** Train a state-based PPO policy in Isaac Sim that takes `(relative cloth pose, arm joints, base velocity)` and smoothly drives + unfolds the arm into a ready-to-grasp pose simultaneously—no clunky "stop, turn, drive, stop, unfold" steps.
- **Robustness via DAgger / Failure Recovery:** Log real-world missed grasps, collect short correction demos, and retrain ACT (or test a small RL residual policy for tricky folds/corners).
- **Vision-Language "Smart" Search:** Swap in a VLM/open-vocabulary detector so the robot can also ignore baby toys/socks—or sort *clean* vs. *dirty* / *clothes* vs. *toys* into different bins.
- **Automatic Laundry Patrol & Auto-Docking:** Add an AprilTag on a charging dock so the robot runs on a schedule (e.g., after naps), tidies up, and parks itself back on the charger.
- **Optional Z-Lift Mast:** Add a 3D-printed/extrusion belt or lead-screw elevator if you later want to reach changing tables, beds, or counters (not needed for floor cloths!).

---

## 6. Minimum Starter Shopping List (Phases 1–2)

- [ ] 2x geared DC motors with **quadrature encoders** + wheels & 1–2 swivel casters *(or a pre-built encoder chassis)*
- [ ] 1x dual motor driver (H-bridge) + **ESP32**
- [ ] 1x battery pack (e.g., 3S/4S LiFePO4 or LiPo) + fuse, main switch, physical **E-stop**, and buck converters for compute & SO-101
- [ ] 1x onboard computer (Raspberry Pi 5, Jetson Orin Nano, or spare mini-PC/laptop)
- [ ] 1x washable/removable **plastic liner tray or bin** (onboard cloth cargo bin) + foam bumper strip
- [ ] 1x 2D LiDAR (RPLIDAR C1/A1 or LD19) + IMU (BNO085) *(can wait until Phase 2)*
- [x] Existing SO-101 arm, joystick, cameras, 3D printer, and GPU PC

### Filaments to Buy (No AMS Needed — Single-Color Printing)

> All colors in `design/so101_mobile_base.FCStd` are **visual guides only** so parts are easy to tell apart in FreeCAD. Every part is a separate STL and prints cleanly in **one single color** with zero mid-print filament swaps.

| Material | Qty to Buy | Parts Covered | Est. Filament Used |
| :--- | :--- | :--- | :--- |
| **PETG** *(recommended for strength, warm electronics bay & washable bin)* — or **PLA+** *(easiest to print)* | **2 × 1 kg spools** *(same color is fine!)* | All 14 structural parts (decks, splice plates, 8 pillars, motor mounts, arm riser, bin cradle, mast, LiDAR & camera mounts) + optional `cargo_bin_tray.stl` *(leaves ~800 g spare for test fits & revisions)* | ~931 g structural + ~208 g tray = **~1,139 g** |
| **TPU 95A** *(optional — soft baby-safe bumper)* | **1 × 0.25–0.5 kg spool** *(or skip & glue EVA foam strip onto rigid bumper)* | `bumper_front.stl` | **~46 g** |

- [ ] 2 × 1 kg **PETG** (or **PLA+**) spools — pick **1 color** for zero swaps *(e.g. dark grey or black hides scuffs; skip printing the cargo bin tray to drop to ~931 g if you use a washable plastic food container)*
- [ ] *(Optional)* 1 × 0.25–0.5 kg **TPU 95A** spool for the soft front bumper *(alternative: print `bumper_front.stl` in PETG/PLA+ and stick on baby-safe EVA foam edge tape)*

---

## 7. Quick Decisions to Lock In Next

- **Onboard compute:** Raspberry Pi 5, Jetson Orin Nano, or spare laptop/mini-PC?
- **Floors in your house:** Hardwood/tile only, or rugs/carpets/door thresholds?
- **Unloading style:** Direct pick-and-carry (1 cloth/trip) vs. onboard cargo bin + ACT unload vs. servo tilt-dump chute?
- **Base style:** 2WD differential drive with encoders vs. LeKiwi 3-wheel omni base?
