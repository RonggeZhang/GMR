import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer


def main() -> int:
    parser = argparse.ArgumentParser("Test MuJoCo XML loading")
    parser.add_argument(
        "--xml",
        type=str,
        default="assets/Ddog/Ddog.xml",
        help="Path to MuJoCo XML file.",
    )
    parser.add_argument(
        "--print_joints",
        action="store_true",
        default=False,
        help="Print all joint names if loading succeeds.",
    )
    parser.add_argument(
        "--no_viewer",
        action="store_true",
        default=False,
        help="Do not launch MuJoCo viewer window.",
    )
    args = parser.parse_args()

    xml_path = Path(args.xml).expanduser().resolve()
    if not xml_path.exists():
        print(f"[ERROR] XML file not found: {xml_path}")
        return 1

    print(f"[INFO] Loading XML: {xml_path}")
    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    except Exception as e:
        print(f"[FAIL] MuJoCo failed to load XML:\n{e}")
        return 2

    print("[OK] MuJoCo loaded XML successfully.")
    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, njnt={model.njnt}")

    if args.print_joints:
        print("joints:")
        for jid in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if jname is None:
                jname = f"<unnamed_{jid}>"
            print(f"  {jid:02d}: {jname}")

    if not args.no_viewer:
        print("[INFO] Launching MuJoCo viewer, close window to exit.")
        data = mujoco.MjData(model)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = 120.0
            viewer.cam.elevation = -20.0
            while viewer.is_running():
                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(1 / 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
