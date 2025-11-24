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
from gx_utils.dtype import ID,ListPlan,ListTask,ListScene,ListPlan
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *


urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
traj=np.load('/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/circle/UnitreeG1_66377/s2/kitchen1_counter_3_kitchen1/0/001_reaching/motion.npz')
robot = PinRobotModel(urdf_G1)
qposes = traj['qpos'][:,7:]
global_trans = traj['qpos'][:,:3] - traj['qpos'][0,:3][None]
global_quat = traj['qpos'][:,3:7]

vis = Vis()
all_vis = []
for i in tqdm(range(len(qposes))):
    frame_vis = []
    qpos = np.zeros(53)
    qpos[:22] = qposes[i][:22]
    qpos[22] = 1.3
    qpos[34:41] = qposes[i][22:29]
    trans = global_trans[i]
    rot = quat2rot(global_quat[i])
    vis_G1 = vis.robot(urdf_G1,qpos=qpos,trans=trans,rot=rot,mesh_type='visual', opacity=1.0,unpack=False)
    frame_vis += vis_G1

    scale = np.array([0.05,0.05,0.05])
    local_trans = np.array([-0.05, -0.15, -0.02])
    trans, rot = robot.fk_link(qpos, link='L_hand_base_link')
    trans = trans + np.einsum('ab,b->a', rot, local_trans)
    box_trans = np.einsum('ab,b->a', quat2rot(global_quat[i]), trans) + global_trans[i]
    vis_box = vis.box(scale=scale, trans=box_trans, rot=np.eye(3), color='yellow')
    # frame_vis += vis_box
    all_vis.append(frame_vis)

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_circle")