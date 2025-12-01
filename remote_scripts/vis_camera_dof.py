import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
from typing import Optional, Union, Dict, List
import trimesh as tm
import numpy as np
import torch
import json
from transforms3d.quaternions import mat2quat
import yaml
from yaml import Loader
from tqdm import tqdm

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
from gx_utils.file_manager import load_scene
from gx_utils.dtype import ID,ListPlan,ListTask,ListScene,ListPhysics
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
from sim_data_gen.G1.robot_cfg import G1_HOME_POSE, get_robot_cfg
urdf_G1 = "/DATA/disk0/GalbotVLA/motion_retargeting/loco_mujoco/models/unitree_g1/g1_31dof_vis.urdf"
pin_model = PinRobotModel(urdf_G1)
vis = Vis()

robot_cfg = get_robot_cfg("G1")
sensor_camera = robot_cfg.sensor_camera
num_cam = 0

traj_38_path = '/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/circle/circle_retarget_data/UnitreeG1_266377/s4/laundryroom1_shelf_1_laundryroom1/0/001_A_reaching/motion.npz.npy'
traj_38 = np.load(traj_38_path)[None][0]
data_key = '/'.join(traj_38_path.split('/')[-5:-1])
cam_vec_traj = np.load('/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/circle_smpl/camera_vec/all_traj_vec.npy', allow_pickle=True)[None][0][data_key]
all_vis = []
for frame in range(len(traj_38)):
    qpos = traj_38[frame, 7:]
    qpos = np.concatenate([
        qpos[:15],
        qpos[-2:],
        qpos[15:-2]
    ])
    trans = traj_38[frame, :3]
    rot = quaternion_to_matrix(traj_38[frame, 3:7])
    cam_vec = cam_vec_traj[frame]
    assert len(qpos) == 31
    vis_G1 = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=0.4,unpack=False, trans=trans, rot=rot)
    eef_pose = pin_model.fk_link(qpos, link='head_cam_pitch_link')
    trans_link = np.array(eef_pose[0])
    rot_link = np.array(eef_pose[1])
    rot_link = np.einsum('ab,bc->ac', rot, rot_link)
    trans_link = np.einsum('ab,b->a', rot, trans_link) + trans

    delta_extrinsics = np.eye(4)
    delta_extrinsics[1,3] = 0.05
    delta_extrinsics[:3,:3] = np.array([
            [0, 0, -1, ],
            [1, 0, 0, ],
            [ 0, -1, 0, ],
        ])
    delta_rot = delta_extrinsics[:3,:3]
    delta_trans = delta_extrinsics[:3,3]

    rot_draw_frame = np.einsum('ab,bc->ac', rot_link, delta_rot)
    trans_draw_frame = np.einsum('ab,b->a', rot_link, delta_trans) + trans_link
    vis_camerax = vis.arrow(trans=trans_draw_frame, rot=rot_draw_frame, axis='+x', color='blue', length=0.05)
    vis_cameray = vis.arrow(trans=trans_draw_frame, rot=rot_draw_frame, axis='+y', color='yellow', length=0.05)
    vis_cameraz = vis.arrow(trans=trans_draw_frame, rot=rot_draw_frame, axis='+z', length=0.5, width=0.2)

    frame_vis = vis_G1 + vis_cameraz + vis_camerax + vis_cameray
    # vis_cameraz = vis.line(trans_draw_frame, trans_draw_frame+cam_vec*0.5, width=5)
    # frame_vis = vis_G1 + vis_cameraz
    all_vis.append(frame_vis)

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/head_camera")