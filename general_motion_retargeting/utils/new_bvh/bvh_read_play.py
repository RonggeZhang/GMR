import argparse
import time
from typing import Iterable

import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

from general_motion_retargeting.utils.xsens_vendor.BVHParser import (
    Anim,
    BVHParser,
    remove_quat_discontinuities,
)


AXIS_TO_IDX = {"x": 0, "y": 1, "z": 2}


def _validate_axis_order(order: str, arg_name: str) -> str:
    order = order.lower()
    if sorted(order) != ["x", "y", "z"] or len(order) != 3:
        raise ValueError(f"{arg_name} must be a permutation of xyz, got: {order}")
    return order


def _parse_vec3(text: str, arg_name: str) -> np.ndarray:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{arg_name} must be 'x,y,z', got: {text}")
    try:
        vec = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=float)
    except ValueError as e:
        raise ValueError(f"{arg_name} contains non-numeric values: {text}") from e
    return vec


def _reorder_xyz_values(values: np.ndarray, axis_order: str) -> np.ndarray:
    idx = [AXIS_TO_IDX[c] for c in axis_order]
    return values[..., idx]


def _euler_xyz_to_quat_wxyz(euler_xyz_deg: np.ndarray, euler_order: str) -> np.ndarray:
    return _euler_xyz_to_quat_wxyz_with_mode(euler_xyz_deg, euler_order, intrinsic=True)


def _euler_xyz_to_quat_wxyz_with_mode(
    euler_xyz_deg: np.ndarray, euler_order: str, intrinsic: bool
) -> np.ndarray:
    angles = np.stack([euler_xyz_deg[..., AXIS_TO_IDX[c]] for c in euler_order], axis=-1)
    flat_angles = angles.reshape(-1, 3)
    seq = euler_order.upper() if intrinsic else euler_order.lower()
    flat_quat = R.from_euler(seq, flat_angles, degrees=True).as_quat(
        scalar_first=True
    )
    quat = flat_quat.reshape(*angles.shape[:-1], 4)
    return quat


def _extract_canonical_motion(
    parser: BVHParser, start: int | None, end: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Extract motion in canonical xyz semantics using channel names."""
    st = 0 if start is None else start
    ed = parser.num_frames if end is None else end
    if st < 0 or ed > parser.num_frames or st >= ed:
        raise ValueError(
            f"Invalid frame range: start={st}, end={ed}, num_frames={parser.num_frames}"
        )

    frames = parser.frames[st:ed]
    fnum = len(frames)
    n_joints = len(parser.names)

    # local positions: offsets for all joints, root overwritten by frame translations
    positions_xyz = np.array(parser.offsets)[np.newaxis].repeat(fnum, axis=0)
    rotations_xyz = np.zeros((fnum, n_joints, 3), dtype=np.float64)

    for fi, frame_data in enumerate(frames):
        channel_idx = 0
        for node_idx, (node, _) in enumerate(parser.channel_map):
            channels = node.channels
            n = len(channels)
            data = frame_data[channel_idx : channel_idx + n]
            channel_idx += n
            if n == 0:
                continue

            channel_to_value = {ch: data[i] for i, ch in enumerate(channels)}
            if "Xposition" in channel_to_value:
                positions_xyz[fi, node_idx, :] = np.array(
                    [
                        channel_to_value["Xposition"],
                        channel_to_value["Yposition"],
                        channel_to_value["Zposition"],
                    ],
                    dtype=np.float64,
                )
            if "Xrotation" in channel_to_value:
                rotations_xyz[fi, node_idx, :] = np.array(
                    [
                        channel_to_value["Xrotation"],
                        channel_to_value["Yrotation"],
                        channel_to_value["Zrotation"],
                    ],
                    dtype=np.float64,
                )
    return rotations_xyz, positions_xyz


def _iter_nodes(root) -> Iterable:
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children))


def _print_anim_diagnostics(quats: np.ndarray, positions: np.ndarray) -> None:
    print("\n=== Anim Diagnostics ===")
    print(f"shape(quats)={quats.shape}, shape(positions)={positions.shape}")
    if quats.shape[0] < 2:
        print("Not enough frames for continuity checks.")
        print("=== End Diagnostics ===\n")
        return

    root_pos = positions[:, 0, :]
    root_step = np.linalg.norm(np.diff(root_pos, axis=0), axis=1)
    print(
        f"root step: min={root_step.min():.6f}, mean={root_step.mean():.6f}, max={root_step.max():.6f}"
    )
    print(f"root pos range: min={root_pos.min(axis=0)}, max={root_pos.max(axis=0)}")

    quat_norm = np.linalg.norm(quats, axis=-1)
    quat_norm_err = np.abs(quat_norm - 1.0)
    print(
        f"quat norm error: max={quat_norm_err.max():.6e}, mean={quat_norm_err.mean():.6e}"
    )

    dots = np.sum(quats[1:] * quats[:-1], axis=-1)
    dots_abs = np.clip(np.abs(dots), 0.0, 1.0)
    rel_angles = np.degrees(2.0 * np.arccos(dots_abs))
    print(
        f"relative quat angle(deg): mean={rel_angles.mean():.4f}, max={rel_angles.max():.4f}"
    )
    print(f"possible jumps (angle > 45 deg): {int(np.sum(rel_angles > 45.0))}")
    print("=== End Diagnostics ===\n")


def _print_root_compare(
    raw_root_pos_xyz: np.ndarray,
    raw_root_rot_xyz_deg: np.ndarray,
    mj_root_pos: np.ndarray,
    mj_root_quat_wxyz: np.ndarray,
    rot_euler_order: str,
) -> None:
    print("\n=== Root Compare (Raw BVH vs MuJoCo Input) ===")
    raw_pos_min = raw_root_pos_xyz.min(axis=0)
    raw_pos_max = raw_root_pos_xyz.max(axis=0)
    raw_pos_span = raw_pos_max - raw_pos_min
    print(
        f"raw root pos xyz: min={raw_pos_min}, max={raw_pos_max}, span={raw_pos_span}"
    )

    raw_rot_min = raw_root_rot_xyz_deg.min(axis=0)
    raw_rot_max = raw_root_rot_xyz_deg.max(axis=0)
    raw_rot_span = raw_rot_max - raw_rot_min
    print(
        f"raw root rot xyz(deg): min={raw_rot_min}, max={raw_rot_max}, span={raw_rot_span}"
    )

    mj_pos_min = mj_root_pos.min(axis=0)
    mj_pos_max = mj_root_pos.max(axis=0)
    mj_pos_span = mj_pos_max - mj_pos_min
    print(f"mujoco root pos xyz: min={mj_pos_min}, max={mj_pos_max}, span={mj_pos_span}")

    mj_root_rot_xyz_deg = R.from_quat(mj_root_quat_wxyz, scalar_first=True).as_euler(
        "xyz", degrees=True
    )
    mj_rot_min = mj_root_rot_xyz_deg.min(axis=0)
    mj_rot_max = mj_root_rot_xyz_deg.max(axis=0)
    mj_rot_span = mj_rot_max - mj_rot_min
    print(
        f"mujoco root rot xyz(deg): min={mj_rot_min}, max={mj_rot_max}, span={mj_rot_span}"
    )

    # Compare in the same Euler order used for conversion.
    raw_angles_in_order = np.stack(
        [raw_root_rot_xyz_deg[:, AXIS_TO_IDX[c]] for c in rot_euler_order], axis=-1
    )
    raw_in_order_min = raw_angles_in_order.min(axis=0)
    raw_in_order_max = raw_angles_in_order.max(axis=0)
    print(
        f"raw root rot {rot_euler_order}(deg): "
        f"min={raw_in_order_min}, max={raw_in_order_max}, span={raw_in_order_max - raw_in_order_min}"
    )

    mj_in_order = R.from_quat(mj_root_quat_wxyz, scalar_first=True).as_euler(
        rot_euler_order, degrees=True
    )
    mj_in_order_min = mj_in_order.min(axis=0)
    mj_in_order_max = mj_in_order.max(axis=0)
    print(
        f"mujoco root rot {rot_euler_order}(deg): "
        f"min={mj_in_order_min}, max={mj_in_order_max}, span={mj_in_order_max - mj_in_order_min}"
    )

    # Quaternion geodesic error (robust rotational equivalence metric).
    raw_quat = R.from_euler(rot_euler_order, raw_angles_in_order, degrees=True).as_quat(
        scalar_first=True
    )
    dots = np.sum(raw_quat * mj_root_quat_wxyz, axis=-1)
    dots = np.clip(np.abs(dots), 0.0, 1.0)
    geodesic_deg = np.degrees(2.0 * np.arccos(dots))
    print(
        f"quat geodesic error(deg): mean={geodesic_deg.mean():.6f}, max={geodesic_deg.max():.6f}"
    )
    print("=== End Root Compare ===\n")


def _plot_root_curves(
    raw_root_pos_xyz: np.ndarray,
    raw_root_rot_xyz_deg: np.ndarray,
) -> None:
    frames = np.arange(raw_root_pos_xyz.shape[0])
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(frames, raw_root_pos_xyz[:, 0], label="pos_x")
    axes[0].plot(frames, raw_root_pos_xyz[:, 1], label="pos_y")
    axes[0].plot(frames, raw_root_pos_xyz[:, 2], label="pos_z")
    axes[0].set_title("Raw Root Position (XYZ)")
    axes[0].set_ylabel("Position")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(frames, raw_root_rot_xyz_deg[:, 0], label="rot_x")
    axes[1].plot(frames, raw_root_rot_xyz_deg[:, 1], label="rot_y")
    axes[1].plot(frames, raw_root_rot_xyz_deg[:, 2], label="rot_z")
    axes[1].set_title("Raw Root Rotation (XYZ, deg)")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Degrees")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    plt.show()
    plt.close(fig)
    print("Root curves displayed.")


class BvhMujocoPlayer:
    def __init__(
        self,
        parser: BVHParser,
        anim: Anim,
        use_mj_step: bool = False,
        track_root_camera: bool = False,
    ):
        self.parser = parser
        self.anim = anim
        self.use_mj_step = use_mj_step
        self.track_root_camera = track_root_camera

        xml_content = self.parser.generate_mujoco_xml(frame_0=self.anim.pos[0, 0])
        self.model = mujoco.MjModel.from_xml_string(xml_content)
        self.data = mujoco.MjData(self.model)

        self.joint_qpos = {}
        for name in self.anim.bones:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
            if jid > 0:
                self.joint_qpos[name] = self.model.jnt_qposadr[jid]

    def play(self, frame_time: float) -> None:
        frames = self.anim.quats.shape[0]
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            viewer.cam.distance = 5
            viewer.cam.azimuth = 135
            viewer.cam.elevation = 0.0
            if self.track_root_camera:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = 0
            else:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.fixedcamid = -1

            frame_idx = 0
            while viewer.is_running():
                # root free joint
                self.data.qpos[0:3] = self.anim.pos[frame_idx, 0, :]
                self.data.qpos[3:7] = self.anim.quats[frame_idx, 0, :]

                # ball joints
                for j, name in enumerate(self.anim.bones):
                    if name in self.joint_qpos:
                        qpos_idx = self.joint_qpos[name]
                        self.data.qpos[qpos_idx : qpos_idx + 4] = self.anim.quats[frame_idx, j, :]

                self.data.qvel[:] = 0
                if self.use_mj_step:
                    mujoco.mj_step(self.model, self.data)
                else:
                    mujoco.mj_forward(self.model, self.data)

                viewer.sync()
                time.sleep(frame_time)
                frame_idx = (frame_idx + 1) % frames


def build_anim_from_bvh(
    bvh_file: str,
    scale: float,
    pos_axis_map: str,
    rot_euler_order: str,
    start: int | None,
    end: int | None,
    reset_to_zero: bool,
    euler_intrinsic: bool,
    root_pos_offset: np.ndarray,
    plot_root_curves: bool,
) -> tuple[BVHParser, Anim, float]:
    # Parse BVH in canonical xyz semantic space first.
    parser = BVHParser(axis_order="xyz", scale=scale)
    with open(bvh_file, "r") as f:
        bvh_text = f.read()
    parser.parse(bvh_text, start=start, end=end, reset_to_zero=False)
    rotations_xyz, positions_xyz = _extract_canonical_motion(parser, start, end)
    raw_root_pos_xyz = positions_xyz[:, 0, :].copy()
    raw_root_rot_xyz_deg = rotations_xyz[:, 0, :].copy()

    # Explicit position axis mapping for root/local offsets.
    positions = _reorder_xyz_values(positions_xyz, pos_axis_map)
    offsets = _reorder_xyz_values(np.array(parser.offsets), pos_axis_map)

    # Keep parser tree offsets consistent with XML generation.
    for node, off in zip(_iter_nodes(parser.root), offsets):
        node.offset = off.tolist()
    parser.offsets = offsets.tolist()

    # Explicit rotation conversion: xyz-components -> chosen Euler order.
    quats = _euler_xyz_to_quat_wxyz_with_mode(
        rotations_xyz, rot_euler_order, intrinsic=euler_intrinsic
    )
    quats = remove_quat_discontinuities(quats)

    parents = np.array(parser.parents, dtype=int)
    if reset_to_zero:
        positions[:, 0] -= positions[0, 0]
        positions[:, 0] = parser.compensate_displacements(quats[:, 0], positions[:, 0])
        quats[:, 0] = parser.compensate_z_rotation(quats[:, 0])

    if np.any(root_pos_offset != 0.0):
        positions[:, 0] += root_pos_offset.reshape(1, 3)

    anim = Anim(quats, positions, offsets, parents, parser.names)
    _print_root_compare(
        raw_root_pos_xyz=raw_root_pos_xyz,
        raw_root_rot_xyz_deg=raw_root_rot_xyz_deg,
        mj_root_pos=anim.pos[:, 0, :],
        mj_root_quat_wxyz=anim.quats[:, 0, :],
        rot_euler_order=rot_euler_order,
    )
    if plot_root_curves:
        _plot_root_curves(raw_root_pos_xyz, raw_root_rot_xyz_deg)
    return parser, anim, parser.frame_time


def main() -> None:
    argp = argparse.ArgumentParser("Read BVH and play in MuJoCo")
    argp.add_argument("--bvh_file", required=True, type=str, help="Path to BVH file.")
    argp.add_argument("--scale", default=0.01, type=float, help="Position scaling factor.")
    argp.add_argument(
        "--pos_axis_map",
        default="xyz",
        type=str,
        help="Map BVH xyz positions to MuJoCo axes, e.g. xyz/zxy.",
    )
    argp.add_argument(
        "--rot_euler_order",
        default="yxz",
        type=str,
        help="Euler order used to convert per-joint rotation channels to quaternions.",
    )
    argp.add_argument("--start", default=None, type=int, help="Start frame index.")
    argp.add_argument("--end", default=None, type=int, help="End frame index.")
    argp.add_argument(
        "--reset_to_zero",
        action="store_true",
        default=False,
        help="Reset root displacement and heading to zero.",
    )
    argp.add_argument(
        "--use_mj_step",
        action="store_true",
        default=False,
        help="Use mj_step instead of mj_forward in playback loop.",
    )
    argp.add_argument(
        "--track_root_camera",
        action="store_true",
        default=True,
        help="Track root with camera.",
    )
    argp.add_argument(
        "--no_track_root_camera",
        dest="track_root_camera",
        action="store_false",
        help="Disable root tracking camera and use free camera.",
    )
    argp.add_argument(
        "--euler_intrinsic",
        action="store_true",
        default=False,
        help="Interpret BVH Euler order as intrinsic rotations (recommended for BVH).",
    )
    argp.add_argument(
        "--root_pos_offset",
        default="0,0,0",
        type=str,
        help="Global root position offset in xyz, e.g. 0,0,0.5",
    )
    argp.add_argument(
        "--plot_root_curves",
        action="store_true",
        default=False,
        help="Plot raw root pos/rot curves to an image file.",
    )
    args = argp.parse_args()

    pos_axis_map = _validate_axis_order(args.pos_axis_map, "--pos_axis_map")
    rot_euler_order = _validate_axis_order(args.rot_euler_order, "--rot_euler_order")
    root_pos_offset = _parse_vec3(args.root_pos_offset, "--root_pos_offset")

    parser, anim, frame_time = build_anim_from_bvh(
        bvh_file=args.bvh_file,
        scale=args.scale,
        pos_axis_map=pos_axis_map,
        rot_euler_order=rot_euler_order,
        start=args.start,
        end=args.end,
        reset_to_zero=args.reset_to_zero,
        euler_intrinsic=args.euler_intrinsic,
        root_pos_offset=root_pos_offset,
        plot_root_curves=args.plot_root_curves,
    )
    _print_anim_diagnostics(anim.quats, anim.pos)
    print(
        f"Playing {args.bvh_file} | frame_time={frame_time:.6f} | "
        f"pos_axis_map={pos_axis_map} | rot_euler_order={rot_euler_order} | "
        f"root_pos_offset={root_pos_offset.tolist()} | "
        f"euler_intrinsic={args.euler_intrinsic} | "
        f"track_root_camera={args.track_root_camera}"
    )
    BvhMujocoPlayer(
        parser,
        anim,
        use_mj_step=args.use_mj_step,
        track_root_camera=args.track_root_camera,
    ).play(frame_time)


if __name__ == "__main__":
    main()
