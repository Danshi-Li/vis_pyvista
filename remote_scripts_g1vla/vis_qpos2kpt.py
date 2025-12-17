import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
import trimesh as tm
import numpy as np
import torch
import json
from tqdm import tqdm
import random
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from vis_pyvista.utils import quaternion_to_matrix
from vis_pyvista.vis_save import Vis
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *
from gx_utils.dtype import *
from gx_utils.robot.robot_model.pin_model import PinRobotModel
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"  #g1_29dof.urdf"
robot = PinRobotModel(urdf_G1)

def yaw_diff(self, q1: np.ndarray, q2: np.ndarray, initial_yaw=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算两个四元数之间的偏航角差"""
    R1 = R.from_quat(q1, scalar_first=False).as_matrix()
    R2 = R.from_quat(q2, scalar_first=False).as_matrix()

    yaw1 = np.arctan2(R1[1, 0], R1[0, 0])
    yaw2 = np.arctan2(R2[1, 0], R2[0, 0])

    diff = yaw1 + initial_yaw - yaw2
    normalized_diff = np.arctan2(np.sin(diff), np.cos(diff))
    return normalized_diff, yaw1, yaw2

gt_path = '/DATA/disk0/GalbotVLA/galbot_mj/storage/data/mocap/loco_grasp_dev/v8_mm_command_2_scene_004f900c-468a-4f70-83cc-aa2c98875264_modified@000010@example52043-0to756.npz'
gt_traj = np.load(gt_path,allow_pickle=True)['qpos'][15:-15]
original_data = np.load('/DATA/disk0/GalbotVLA/motion_matching/storage/data/loco_grasp_v8/v8_mm_command_2_scene_004f900c-468a-4f70-83cc-aa2c98875264_modified@000010@example52043.npz',allow_pickle=True)

traj_flags = original_data['traj_flags'][:756]
original_traj = original_data['traj_robot_matched'][:756]
assert len(gt_traj) == len(original_traj)

stage_color_dict = {
    0: 'red',
    1: 'orange',
    2: 'yellow',
    3: 'green',
    4: 'cyan',
    5: 'blue',
}

metric = dict()

vis = Vis()
all_vis = []
vec_metrics = []
for i in tqdm(range(len(gt_traj))):
    frame_vis = []
    qpos_gt = np.concatenate([
        gt_traj[i,7:7+22],
        original_traj[i,7+22:7+34],
        gt_traj[i,7+22:7+29],
        original_traj[i,7+41:7+53],
    ])
    qpos_original = np.concatenate([
        original_traj[i,7:7+22],
        original_traj[i,7+22:7+34],
        original_traj[i,7+34:7+41],
        original_traj[i,7+41:7+53],
    ])
    R_gt = quat2rot(gt_traj[i,3:7])
    R_original = quat2rot(original_traj[i,3:7])
    T_gt = gt_traj[i,:3]
    T_original = original_traj[i,:3]
    vis_gt = vis.robot(urdf_G1,qpos=qpos_gt,mesh_type='visual', opacity=1.0,trans=T_gt, rot=R_gt, color=stage_color_dict[traj_flags[i]])
    vis_original = vis.robot(urdf_G1,qpos=qpos_original,mesh_type='visual', opacity=1.0,trans=T_original, rot=R_original, color='pink')
    frame_vis += vis_gt
    frame_vis += vis_original
    all_vis.append(frame_vis)

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/vis_qpos2kpt")