import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
from typing import Optional, Union, Dict, List
import numpy as np
import torch
import json
from tqdm import tqdm
import random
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
from vis_pyvista.vis_save import Vis
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *
from gx_utils.dtype import *
from gx_utils.robot.robot_model.pin_model import PinRobotModel

urdf = '/mnt/afs/keyubin/Code/Dexonomy-private/third_party/BODex/src/curobo/content/assets/robot/shadow_hand/ur10e_shadow_sim.urdf'
robot = PinRobotModel(urdf)
traj_root = '/mnt/afs/keyubin/Code/Dexonomy-private/output/v8_obj_real_shadow/succ_traj/1_Large_Diameter'
sub1 = random.choice(os.listdir(traj_root))
sub2 = random.choice(os.listdir(f'{traj_root}/{sub1}'))
sub3 = random.choice(os.listdir(f'{traj_root}/{sub1}/{sub2}'))
sub4 = random.choice(os.listdir(f'{traj_root}/{sub1}/{sub2}/{sub3}'))
traj_path = f'{traj_root}/{sub1}/{sub2}/{sub3}/{sub4}'
traj_data = np.load(traj_path, allow_pickle=True)[None][0]
obj_name = traj_path.split('/')[-4]
obj_dataset = traj_data['scene_path'].split('/')[2]
obj_path = f'/mnt/afs/keyubin/Code/Dexonomy-private/assets/object//{obj_dataset}/processed_data/{obj_name}/mesh/simplified.obj'
obj_scale = np.array([int(traj_path.split('/')[-2][5:8])]*3) * 0.01
state_traj = traj_data['traj_state_qpos']   # 37dim = 6franka + 2wrist + 22qpos + 7objpos
hand_arm_qtraj = state_traj[:,:30]
obj_traj = state_traj[:,30:]
print(traj_path)
ctrl_traj = traj_data['traj_ctrl_qpos']

vis = Vis()
all_vis = []
for i in tqdm(range(len(hand_arm_qtraj))):
    frame_vis = []
    vis_robot = vis.robot(urdf,qpos=hand_arm_qtraj[i], opacity=1.0, color='purple', mesh_type='visual', name='robot_state')
    vis_ctrl = vis.robot(urdf,qpos=ctrl_traj[i], opacity=1.0, color='yellow', mesh_type='visual', name='robot_ctrl')
    vis_obj = vis.mesh(path=obj_path, scale=obj_scale, trans=obj_traj[i,:3], rot=quat2rot(obj_traj[i,3:7]), color='blue', name='target')

    frame_vis += vis_robot
    frame_vis += vis_ctrl
    frame_vis += vis_obj
    all_vis.append(frame_vis)

vis.save(all_vis,"/mnt/afs/DexGraspData/Temp_Visualization/outputs/example_traj")