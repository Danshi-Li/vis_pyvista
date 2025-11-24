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
vis = Vis()

robot_cfg = get_robot_cfg("G1")
sensor_camera = robot_cfg.sensor_camera
num_cam = 0

qpos = np.zeros(53)
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
pin_model = PinRobotModel(urdf_G1)
vis_G1 = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=0.4,unpack=False)
eef_pose = pin_model.fk_link(qpos, link=sensor_camera[num_cam].link)
trans_link = np.array(eef_pose[0])
rot_link = np.array(eef_pose[1])

delta_extrinsics = sensor_camera[num_cam].extrinsics
delta_rot = delta_extrinsics[:3,:3]
delta_trans = delta_extrinsics[:3,3]

rot = np.einsum('ab,bc->ac', rot_link, delta_rot)
trans = np.einsum('ab,b->a', rot_link, delta_trans) + trans_link
# raise ValueError(delta_rot, delta_trans)
vis_camerax = vis.arrow(trans=trans, rot=rot, axis='+x', color='blue')
vis_cameray = vis.arrow(trans=trans, rot=rot, axis='+y', color='yellow')
vis_cameraz = vis.arrow(trans=trans, rot=rot, axis='+z')

all_vis = vis_G1 + vis_cameraz + vis_camerax + vis_cameray
vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/wrist_camera")