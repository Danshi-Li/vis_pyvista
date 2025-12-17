import numpy as np
import os
import random
import glob
from tqdm import tqdm

from sim_data_gen.galbot_niangao.robot_cfg_ik_lower import get_robot_cfg
from sim_data_gen.G1.ik import IKSolver

from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *

from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from vis_pyvista.utils import (
    to_numpy,
    to_torch,
    to_number,
    rm_r,
    safe_copy,
    serialize_item,
    gen_uuid,
    quaternion_to_matrix
)

def yaw_diff(q_curr: np.ndarray, q_ref: np.ndarray, initial_yaw=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """计算两个四元数之间的偏航角差"""
        R1 = quat2rot(q_ref)
        R2 = quat2rot(q_curr)

        yaw1 = np.arctan2(R1[1, 0], R1[0, 0])
        yaw2 = np.arctan2(R2[1, 0], R2[0, 0])

        diff = yaw1 + initial_yaw - yaw2
        normalized_diff = np.arctan2(np.sin(diff), np.cos(diff))
        return normalized_diff, yaw1, yaw2

QPOS_PERMUTE = [
    0,1,2,
    61,62,
    3,4,5,6,7,8,9,

    15,16,17,18,
    19,20,21,22,
    27,28,29,30,31,
    23,24,25,26,
    10,11,12,13,14,

    32,33,34,35,36,37,38,
    44,45,46,47,
    48,49,50,51,
    56,57,58,59,60,
    52,53,54,55,
    39,40,41,42,43,
]
# QPOS_PERMUTE_WB = np.concatenate([np.array([0,1]), np.array(QPOS_PERMUTE)+2]).tolist()


data_paths = glob.glob(f'{GX_STORAGE_PATH}/retarget_niangao/flipped/**/*.npz')
data_path = random.choice(data_paths)
traj=np.load(data_path,allow_pickle=True)
assert len(traj['dof_pos'][0]) == len(QPOS_PERMUTE), len(traj['dof_pos'][0])
permuted_pos = traj['dof_pos'][:,QPOS_PERMUTE]
robot_upper = PinRobotModel('/mnt/home/lidanshi/Workspace/galbot_vla/src/sim_data_gen/storage/asset/robot/galbot_one_golf/galbot_one_golf_sharpa_upper_ik.urdf')
# robot_whole = PinRobotModel('/mnt/home/lidanshi/Workspace/galbot_vla/src/sim_data_gen/storage/asset/robot/galbot_one_golf/galbot_one_golf_sharpa.urdf')
urdf_upper = '/mnt/home/lidanshi/Workspace/galbot_vla/src/sim_data_gen/storage/asset/robot/galbot_one_golf/galbot_one_golf_sharpa_upper_ik.urdf'
urdf_whole = '/mnt/home/lidanshi/Workspace/galbot_vla/src/sim_data_gen/storage/asset/robot/galbot_one_golf/galbot_one_golf_sharpa_ik.urdf'
all_vis = []
vis = Vis()
last_leg_qpos = np.zeros(5)
for i in tqdm(range(len(traj['dof_pos']))[:50]):
    frame_vis = []
    # setup robot base at the same xy under pelvis
    base_trans = traj['root_pos'][i]
    base_trans[2] = 0
    yaw_pelvis, _, _ = yaw_diff(traj['root_rot'][i], np.array([1,0,0,0]))
    base_rot = euler2rot(np.array([0,0,-yaw_pelvis]))

    # solve pelvis pose
    free_root_T = traj['root_pos'][i]
    free_root_R = quat2rot(traj['root_rot'][i])
    pose_rf = robot_upper.fk_link(permuted_pos[i], link='leg_link5')
    T_rf, R_rf = pose_rf
    pelvis_R_wf = np.einsum('ab,bc->ac', free_root_R, R_rf)
    pelvis_T_wf = np.einsum('ab,b->a',free_root_R, T_rf) + free_root_T

    # get pelvis pose in robot frame
    rot_rf = np.einsum('ab,bc->ac', base_rot.T, pelvis_R_wf)
    trans_rf = np.einsum('ab,b->a', base_rot.T, pelvis_T_wf-base_trans)
    
    # xxx = robot_upper.fk_link(np.zeros(63), link='leg_link5')[1]
    # yyy = robot_whole.fk_link(np.zeros(65), link='leg_link5')[1]
    # delta_root_rot = np.einsum('ab,bc->ac',yyy, xxx.T)
    # import pdb;pdb.set_trace()

    robot_config = get_robot_cfg("galbot_niangao")
    ik_solver = IKSolver.init(robot_config, ik_type='analytic', fixed_qpos=permuted_pos[i,3:].tolist())
    succ_grasp, goal_qpos = ik_solver.ik(trans_rf, rot_rf, qpos=last_leg_qpos, silent=True)
    frame_vis += vis.robot(urdf_upper,qpos=permuted_pos[i],trans=free_root_T,rot=free_root_R,mesh_type='visual', opacity=0.5,unpack=False,color='green')
    frame_vis += vis.robot(urdf_whole,qpos=np.concatenate([goal_qpos,permuted_pos[i,3:]]),trans=base_trans,rot=base_rot,mesh_type='visual', opacity=1.0,unpack=False)
    all_vis.append(frame_vis)
    if succ_grasp:
        last_leg_qpos = goal_qpos
    else:
        # print("IK failed at step ", i)
        last_leg_qpos = goal_qpos
        # raise ValueError

vis.save(all_vis,"/mnt/home/lidanshi/Visualization/output/vis_ik_omni")