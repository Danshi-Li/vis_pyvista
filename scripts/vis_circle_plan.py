import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
from typing import Optional, Union, Dict, List
import trimesh as tm
import numpy as np
import torch
import json
from transforms3d.quaternions import mat2quat, quat2mat
import yaml
from yaml import Loader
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
from gx_utils.file_manager import load_scene
from gx_utils.dtype import ID,ListPlan,ListTask,ListScene,ListPlan,ListPhysics
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *
from gx_utils.dtype import *
from sim_data_gen.G1.traj_processor import TrajPostProcessor
from sim_data_gen.G1.robot_cfg import get_robot_cfg
import gx_utils.file_manager as fm
robot_cfg = get_robot_cfg('G1')

def load_yaml(file_path: Union[str, Dict]) -> Dict:
    """Load yaml file and return as dictionary. If file_path is a dictionary, return as is.

    Args:
        file_path: File path to yaml file or dictionary.

    Returns:
        Dict: Dictionary containing yaml file content.
    """
    if isinstance(file_path, str):
        with open(file_path) as file_p:
            yaml_params = yaml.load(file_p, Loader=Loader)
    else:
        yaml_params = file_path
    return yaml_params

scene_uid = random.choice(sorted(os.listdir(f'{GX_STORAGE_PATH}/sim/plan/v5_grasp/')))
# scene_uid = 'example17989'

plan_path = f'{GX_STORAGE_PATH}/sim/plan/v5_grasp/{scene_uid}/0/plan.h5'
plans = ListPlan.load_h5_list(plan_path)
# for i_plan in range(len(plans)):
#     if len(plans[i_plan].traj[0]) == 192:
#         break
i_plan= 0
plan = plans[i_plan]

scene_path = f'{GX_STORAGE_PATH}/sim/scene/v5_grasp/{scene_uid}/0/scene.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[plan.id_scene.index]
physics_path = f'{GX_STORAGE_PATH}/sim/physics/v5_grasp/{scene_uid}/0/physics.h5'
physicss = ListPhysics.load_h5_list(physics_path)[0]
physics = physicss[plan.id_scene.index]
task_path = f'{GX_STORAGE_PATH}/sim/task/v5_grasp/{scene_uid}/0/task.h5'
tasks = ListTask.load_h5_list(task_path)
task = tasks[plan.id_task.index]
print(scene.motion_dir)
vis = Vis()
all_vis = []

# post_processor = TrajPostProcessor(
#                 robot_cfg,
#                 infer_dt=0.1,
#                 weighted_q_vel=0.025,
#                 lift_qvel=0.025,
#                 squeeze_steps=24,
#                 lift_steps=20,
#                 lift_height=0.05,
#                 as_gripper=True
#             )
# lift_traj, traj_flags, closeness = post_processor.generate_3dfront_lift_traj(plan.traj[0], None, fm.load_scene(plan.id_scene))
# padding_mocap = np.concatenate([plan.traj[0][-1:,:7]]*len(lift_traj))
# lift_traj = np.concatenate([padding_mocap,lift_traj],axis=-1)
# plan.traj[0] = np.concatenate([plan.traj[0], lift_traj])
for i in tqdm(range(len(plan.traj[0]))):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
    qpos =plan.traj[0][i]
    target_pose = plan.target_traj[0][min(i, len(plan.target_traj[0])-1)]

    # visualize fitted tabletop
    
    for table in scene.obj_dict.values():
        if isinstance(table, Mesh):
            # print(table.path)
            table_T = table.pose
            table_trans = deepcopy(table_T[:3,3])
            table_rot = table_T[:3,:3]
            table_scale = table.scale
            color = 'red' if not 'collision_free' in table.name else None
            if table.name == 'target':
                color = 'cyan'
            vis_table = vis.mesh(path=table.path,scale=table_scale,trans=table_trans,rot=table_rot, color=color)
            frame_vis += vis_table
        elif isinstance(table, Box):
            table_T = table.pose
            table_trans = deepcopy(table_T[:3,3])
            table_rot = table_T[:3,:3]
            table_scale = table.size
            vis_table = vis.box(scale=table_scale,trans=table_trans, rot=table_rot, color='yellow')
            frame_vis += vis_table

    # visualize tabletop surface
    # vis_tabletop = vis.box(scale=np.array([0.4,1.8,0.001])*1.2, trans=np.array([-3.4615, -5.2311, 0.40*1.22719753]), opacity=0.8, color='black')
    # frame_vis += vis_tabletop
    if len(qpos) > 53:
        joint_qpos = qpos[7:]
        if i < len(plan.target_traj[0]):
            joint_qpos = np.concatenate([joint_qpos[:34],joint_qpos[34:41],joint_qpos[45:47], joint_qpos[47:49], joint_qpos[51:], joint_qpos[49:51], joint_qpos[41:45]])

        qpos_oracle = physics.traj_state[min(i,len(physics.traj_state)-1)]
        qpos_oracle = np.concatenate([qpos_oracle[:34],qpos_oracle[34:41],qpos_oracle[45:47], qpos_oracle[47:49], qpos_oracle[51:], qpos_oracle[49:51], qpos_oracle[41:45]])
        vis_G1 = vis.robot(urdf_G1,qpos=joint_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=qpos[:3], rot=quat2rot(qpos[3:7]), color='yellow')
        frame_vis += vis_G1
        
        oracle_trans = physics.traj_state_trans[min(i,len(physics.traj_state)-1)]
        oracle_rot = physics.traj_state_rot[min(i,len(physics.traj_state)-1)]
        vis_G1_oracle = vis.robot(urdf_G1,qpos=qpos_oracle,mesh_type='visual', opacity=1.0,unpack=False, trans=qpos[:3], rot=quat2rot(qpos[3:7]))
        frame_vis += vis_G1_oracle

        box_scale = np.array([0.05,0.05,0.05])
        # import pdb;pdb.set_trace()
        vis_target_box = vis.box(scale=box_scale, trans=target_pose[:3,3], rot=target_pose[:3,:3], color='black')
        frame_vis += vis_target_box
    else:
        raise ValueError
        joint_qpos = qpos
        joint_qpos = np.concatenate([joint_qpos[:34],joint_qpos[34:41],joint_qpos[45:47], joint_qpos[47:49], joint_qpos[51:], joint_qpos[49:51], joint_qpos[41:45]])
        # qpos_oracle = np.concatenate([qpos_oracle[:34],qpos_oracle[34:41],qpos_oracle[45:47], qpos_oracle[47:49], qpos_oracle[51:], qpos_oracle[49:51], qpos_oracle[41:45]])
        vis_G1 = vis.robot(urdf_G1,qpos=joint_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=np.zeros(3), rot=task.goal_rot)
        frame_vis += vis_G1


    all_vis.append(frame_vis)
    
vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_plan")