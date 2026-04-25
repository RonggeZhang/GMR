import argparse
import os
import time
from collections.abc import Iterable

import mujoco as mj
import numpy as np
from rich import print
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

import general_motion_retargeting.utils.lafan_vendor.utils as utils
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.xsens_vendor.BVHParser import Anim, BVHParser

AXIS_TO_IDX = {"x": 0, "y": 1, "z": 2}


def _validate_axis_order(order: str, arg_name: str) -> str:
    order = order.lower()
    if len(order) != 3 or sorted(order) != ["x", "y", "z"]:
        raise ValueError(f"{arg_name} must be a permutation of xyz, got: {order}")
    return order


def _parse_vec3(text: str, arg_name: str) -> np.ndarray:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{arg_name} must be 'x,y,z', got: {text}")
    return np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)


def _extract_canonical_motion(parser: BVHParser) -> tuple[np.ndarray, np.ndarray]:
    frames = parser.frames
    fnum = len(frames)
    n_joints = len(parser.names)

    positions_xyz = np.array(parser.offsets, dtype=np.float64)[np.newaxis].repeat(fnum, axis=0)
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


def load_digdogs_bvh_file(args):
    parser = BVHParser(axis_order="xyz", scale=1.0)
    with open(args.bvh_file, "r", encoding="utf-8") as f:
        bvh_text = f.read()
    parser.parse(
        bvh_text,
        start=args.start,
        end=args.end,
        reset_to_zero=False,
    )
    rotations_xyz, positions_xyz = _extract_canonical_motion(parser)

    order = _validate_axis_order(args.rot_euler_order, "--rot_euler_order")
    angles = np.stack([rotations_xyz[..., AXIS_TO_IDX[c]] for c in order], axis=-1)
    seq = order.upper() if args.euler_intrinsic else order.lower()
    quats = R.from_euler(seq, angles.reshape(-1, 3), degrees=True).as_quat(scalar_first=True)
    quats = quats.reshape(*angles.shape[:-1], 4)

    positions = np.array(parser.offsets, dtype=np.float64)[np.newaxis].repeat(len(parser.frames), axis=0)
    positions[:, 0, :] = positions_xyz[:, 0, :]
    positions *= args.scale
    if args.reset_to_zero:
        positions[:, 0, :] -= positions[0, 0, :]

    offsets = np.array(parser.offsets, dtype=np.float64) * args.scale
    parents = np.array(parser.parents, dtype=int)
    anim = Anim(quats, positions, offsets, parents, parser.names)
    global_quats, global_pos = utils.quat_fk(anim.quats, anim.pos, anim.parents)

    if args.apply_lafan_frame_conversion:
        # Match the same world-frame convention used by lafan1 loader.
        rotation_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)
        global_pos = global_pos @ rotation_matrix.T
        for fi in range(global_quats.shape[0]):
            for bi in range(global_quats.shape[1]):
                global_quats[fi, bi] = utils.quat_mul(rotation_quat, global_quats[fi, bi])

    root_offset = _parse_vec3(args.root_pos_offset, "--root_pos_offset")
    if np.any(root_offset != 0.0):
        global_pos = global_pos + root_offset.reshape(1, 1, 3)

    frames = []
    for fi in range(anim.pos.shape[0]):
        result = {}
        for bi, bone in enumerate(anim.bones):
            result[bone] = (global_pos[fi, bi], global_quats[fi, bi])
        frames.append(result)

    # For DigDogs we use a fixed scale assumption, then rely on IK config scaling.
    estimated_height = 1.0
    return frames, estimated_height, parser.frame_time


def _prune_task_set(
    human_to_task: dict,
    tasks: list,
    pos_offsets: dict,
    rot_offsets: dict,
    keep_keys: set[str],
) -> tuple[dict, list, dict, dict]:
    new_human_to_task = {k: v for k, v in human_to_task.items() if k in keep_keys}
    keep_task_ids = {id(v) for v in new_human_to_task.values()}
    new_tasks = [t for t in tasks if id(t) in keep_task_ids]
    new_pos_offsets = {k: v for k, v in pos_offsets.items() if k in keep_keys}
    new_rot_offsets = {k: v for k, v in rot_offsets.items() if k in keep_keys}
    return new_human_to_task, new_tasks, new_pos_offsets, new_rot_offsets


def _configure_debug_mode(retargeter: GMR, debug_mode: str, debug_leg: str) -> set[str]:
    leg_to_human_keys = {
        "FL": {"SKEL_L_Clavicle", "SKEL_L_UpperArm", "SKEL_L_Hand"},
        "FR": {"SKEL_R_Clavicle", "SKEL_R_UpperArm", "SKEL_R_Hand"},
        "RL": {"SKEL_L_Thigh", "SKEL_L_Calf", "SKEL_L_Toe0"},
        "RR": {"SKEL_R_Thigh", "SKEL_R_Calf", "SKEL_R_Toe0"},
    }

    keep_human_keys = {retargeter.human_root_name}
    if debug_mode == "single_leg":
        keep_human_keys.update(leg_to_human_keys[debug_leg])
    elif debug_mode == "full":
        keep_human_keys.update(set(retargeter.human_body_to_task1.keys()))
        keep_human_keys.update(set(retargeter.human_body_to_task2.keys()))

    retargeter.human_body_to_task1, retargeter.tasks1, retargeter.pos_offsets1, retargeter.rot_offsets1 = _prune_task_set(
        retargeter.human_body_to_task1,
        retargeter.tasks1,
        retargeter.pos_offsets1,
        retargeter.rot_offsets1,
        keep_human_keys,
    )
    retargeter.human_body_to_task2, retargeter.tasks2, retargeter.pos_offsets2, retargeter.rot_offsets2 = _prune_task_set(
        retargeter.human_body_to_task2,
        retargeter.tasks2,
        retargeter.pos_offsets2,
        retargeter.rot_offsets2,
        keep_human_keys,
    )

    retargeter.use_ik_match_table1 = retargeter.use_ik_match_table1 and len(retargeter.tasks1) > 0
    retargeter.use_ik_match_table2 = retargeter.use_ik_match_table2 and len(retargeter.tasks2) > 0

    required_human_keys = {retargeter.human_root_name}
    required_human_keys.update(retargeter.pos_offsets1.keys())
    required_human_keys.update(retargeter.pos_offsets2.keys())
    return required_human_keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bvh_file",
        default="assets/DigDogs_Ddog_test/00011/MotionSequence.bvh",
        type=str,
        help="DigDogs BVH file.",
    )
    parser.add_argument("--robot", choices=["Ddog"], default="Ddog")
    parser.add_argument("--record_video", action="store_true", default=False)
    parser.add_argument("--video_path", type=str, default="videos/digdogs_to_ddog.mp4")
    parser.add_argument("--rate_limit", action="store_true", default=True)
    parser.add_argument("--save_path", default=None, help="Path to save robot motion pkl.")
    parser.add_argument("--scale", default=1.0, type=float, help="BVH position scale.")
    parser.add_argument("--reset_to_zero", action="store_true", default=False)
    parser.add_argument("--start", default=None, type=int)
    parser.add_argument("--end", default=None, type=int)
    parser.add_argument(
        "--rot_euler_order",
        default="zxy",
        type=str,
        help="Euler order for BVH channels, e.g. zxy/xyz.",
    )
    parser.add_argument(
        "--euler_intrinsic",
        action="store_true",
        default=True,
        help="Interpret Euler order as intrinsic rotations.",
    )
    parser.add_argument(
        "--no_euler_intrinsic",
        dest="euler_intrinsic",
        action="store_false",
        help="Use extrinsic Euler interpretation.",
    )
    parser.add_argument(
        "--root_pos_offset",
        default="0,0,1.5",
        type=str,
        help="Global root offset in xyz, e.g. 0,0,0.7",
    )
    parser.add_argument(
        "--apply_lafan_frame_conversion",
        action="store_true",
        default=True,
        help="Apply lafan-style global frame conversion before retarget.",
    )
    parser.add_argument(
        "--no_apply_lafan_frame_conversion",
        dest="apply_lafan_frame_conversion",
        action="store_false",
        help="Disable lafan-style frame conversion.",
    )
    parser.add_argument("--loop", action="store_true", default=False)
    parser.add_argument(
        "--debug_mode",
        choices=["full", "base_only", "single_leg"],
        default="full",
        help="Debug retarget scope: full/base_only/single_leg.",
    )
    parser.add_argument(
        "--debug_leg",
        choices=["FL", "FR", "RL", "RR"],
        default="FL",
        help="When debug_mode=single_leg, choose which leg.",
    )
    parser.add_argument(
        "--show_human_targets",
        action="store_true",
        default=False,
        help="Visualize human target frames (debug only).",
    )
    parser.add_argument(
        "--debug_print_every",
        type=int,
        default=30,
        help="Print debug info every N frames (<=0 to disable).",
    )
    args = parser.parse_args()

    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []

    bvh_frames, actual_human_height, frame_time = load_digdogs_bvh_file(args)
    retargeter = GMR(
        src_human="bvh_DigDogs",
        tgt_robot=args.robot,
        actual_human_height=actual_human_height,
    )
    # Ensure initial qpos satisfies joint limits before IK.
    for jid in range(retargeter.model.njnt):
        if int(retargeter.model.jnt_type[jid]) != mj.mjtJoint.mjJNT_HINGE:
            continue
        if not bool(retargeter.model.jnt_limited[jid]):
            continue
        qadr = int(retargeter.model.jnt_qposadr[jid])
        lo, hi = retargeter.model.jnt_range[jid]
        q0 = retargeter.configuration.data.qpos[qadr]
        if q0 < lo or q0 > hi:
            retargeter.configuration.data.qpos[qadr] = 0.5 * (lo + hi)
    mj.mj_forward(retargeter.model, retargeter.configuration.data)
    required_human_keys = _configure_debug_mode(retargeter, args.debug_mode, args.debug_leg)
    motion_fps = int(round(1.0 / frame_time)) if frame_time > 0 else 30

    robot_motion_viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=motion_fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=args.video_path,
    )

    print(f"DigDogs frame_time={frame_time:.6f}, playback_fps={motion_fps}")
    print(
        f"Debug mode: {args.debug_mode}"
        + (f" ({args.debug_leg})" if args.debug_mode == "single_leg" else "")
        + f", targets={len(required_human_keys)} keys"
    )
    pbar = tqdm(total=len(bvh_frames), desc="Retargeting")
    i = 0
    while True:
        pbar.update(1)
        frame_data = {k: v for k, v in bvh_frames[i].items() if k in required_human_keys}
        qpos = retargeter.retarget(frame_data)
        robot_motion_viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            human_motion_data=retargeter.scaled_human_data if args.show_human_targets else None,
            rate_limit=args.rate_limit,
            follow_camera=True,
        )
        if args.debug_print_every > 0 and i % args.debug_print_every == 0:
            pelvis_pos = frame_data[retargeter.human_root_name][0]
            print(
                f"[debug] frame={i} pelvis={np.round(pelvis_pos, 3)} "
                f"base={np.round(qpos[:3], 3)}"
            )

        if args.save_path is not None:
            qpos_list.append(qpos)

        if args.loop:
            i = (i + 1) % len(bvh_frames)
        else:
            i += 1
            if i >= len(bvh_frames):
                break

    if args.save_path is not None:
        import pickle

        root_pos = np.array([qpos[:3] for qpos in qpos_list])
        root_rot = np.array([qpos[3:7][[1, 2, 3, 0]] for qpos in qpos_list])
        dof_pos = np.array([qpos[7:] for qpos in qpos_list])
        motion_data = {
            "fps": motion_fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_body_pos": None,
            "link_body_list": None,
        }
        with open(args.save_path, "wb") as f:
            pickle.dump(motion_data, f)
        print(f"Saved to {args.save_path}")

    pbar.close()
    robot_motion_viewer.close()


if __name__ == "__main__":
    main()
