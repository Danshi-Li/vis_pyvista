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
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *
from gx_utils.dtype import *
from gx_utils.robot.robot_model.pin_model import PinRobotModel
from sim_data_gen.G1.robot_cfg import get_robot_cfg
robot_config = get_robot_cfg("G1")
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
robot = PinRobotModel(urdf_G1)

scene_uids = sorted(os.listdir(f'{GX_STORAGE_PATH}/sim/physics/v5_grasp_physics/'))
scene_uid = random.choice(scene_uids)
# scene_uid = 'example17369'
print(scene_uid)

plan_path = f'{GX_STORAGE_PATH}/sim/plan/v5_grasp/{scene_uid}/0/plan.h5'
plans = ListPlan.load_h5_list(plan_path)
# retreat_plan_path = f'{GX_STORAGE_PATH}/sim/plan/v5_retreat/{scene_uid}/0/plan.h5'
# retreat_plans = ListPlan.load_h5_list(retreat_plan_path)
i_plan= 0
plan = plans[i_plan]
# retreat_plan = retreat_plans[i_plan]
scene_path = f'{GX_STORAGE_PATH}/sim/scene/v5_grasp/{scene_uid}/0/scene.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[plan.id_scene.index]
physics_path = f'{GX_STORAGE_PATH}/sim/physics/v5_grasp_physics/{scene_uid}/0/physics.h5'
physicss = ListPhysics.load_h5_list(physics_path)
physics = physicss[plan.id_scene.index]
target_idx_in_obj_lst = physics.obj_names.index('target')
task_path = f'{GX_STORAGE_PATH}/sim/task/v5_grasp/{scene_uid}/0/task.h5'
tasks = ListTask.load_h5_list(task_path)
task = tasks[plan.id_task.index]
vis = Vis()
all_vis = []

# retreat_plan.traj[0][:,-12:] = physics.traj_state[-1:,-12:]
len_phys = len(physics.traj_state)
# physics.traj_state = np.concatenate([physics.traj_state, retreat_plan.traj[0][:,7:]])
# physics.traj_state_trans = np.concatenate([physics.traj_state_trans, retreat_plan.traj[0][:,:3]])
# physics.traj_state_rot = np.concatenate([physics.traj_state_rot, quat2rot(retreat_plan.traj[0][:,3:7])])
for i in tqdm(range(len(physics.traj_state))):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
    qpos =physics.traj_state[i]
    target_pose = plan.target_traj[0][min(i, len(plan.target_traj[0])-1)]

    # visualize fitted tabletop
    
    for table in scene.obj_dict.values():
        if isinstance(table, Mesh):
            table_T = table.pose
            color = 'red' if not 'collision_free' in table.name else None
            if table.name == 'target':
                color = 'cyan'
                if i < len(physics.obj_pose):
                    table_T = physics.obj_pose[i,target_idx_in_obj_lst]
                else:
                    # TODO: stick obj movement to hand movement
                    # 1. calculate obj2hand 4x4 matrix
                    last_obj_T = physics.obj_pose[-1,target_idx_in_obj_lst]
                    last_hand_rf = robot.fk_link(physics.traj_state[len_phys-1], link='R_hand_base_link')
                    last_hand_wf = np.eye(4)
                    last_hand_wf[:3,3] = np.einsum('ab,b->a', physics.traj_state_rot[len_phys-1], last_hand_rf[0]) + physics.traj_state_trans[len_phys-1]
                    last_hand_wf[:3,:3] = np.einsum('ab,bc->ac', physics.traj_state_rot[len_phys-1], last_hand_rf[1])
                    obj2hand = np.eye(4)
                    obj2hand[:3,:3] = np.einsum('ab,bc->ac', last_hand_wf[:3,:3].T, last_obj_T[:3,:3])
                    obj2hand[:3,3] = np.einsum('ab,b->a', last_hand_wf[:3,:3].T, last_obj_T[:3,3]-last_hand_wf[:3,3])
                    # 2. calculate end-of-lift hand frame 4x4 matrix and current-step hand frame 4x4 matrix
                    curr_hand_rf = robot.fk_link(physics.traj_state[i], link='R_hand_base_link')
                    curr_hand_wf = np.eye(4)
                    curr_hand_wf[:3,3] = np.einsum('ab,b->a', physics.traj_state_rot[i], curr_hand_rf[0]) + physics.traj_state_trans[i]
                    curr_hand_wf[:3,:3] = np.einsum('ab,bc->ac', physics.traj_state_rot[i], curr_hand_rf[1])
                    delta_hand_mat = np.eye(4)
                    delta_hand_mat[:3,:3] = np.einsum('ab,bc->ac', last_hand_wf[:3,:3].T, curr_hand_wf[:3,:3])
                    delta_hand_mat[:3,3] = np.einsum('ab,b->a', last_hand_wf[:3,:3].T, curr_hand_wf[:3,3]-last_hand_wf[:3,3])
                    # 3. delta transform of these two
                    # 4. current obj frame = current hand frame * obj2hand = end-of-lift hand frame * delta hand frame * obj2hand
                    table_T = np.einsum('ab,bc->ac', curr_hand_wf, obj2hand)
                    # table_T = physics.obj_pose[-1,target_idx_in_obj_lst]
                    

            table_trans = deepcopy(table_T[:3,3])
            table_rot = table_T[:3,:3]
            table_scale = table.scale
            
            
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
        joint_qpos = qpos
        joint_qpos = np.concatenate([joint_qpos[:34],joint_qpos[34:41],joint_qpos[45:47], joint_qpos[47:49], joint_qpos[51:], joint_qpos[49:51], joint_qpos[41:45]])
        # qpos_oracle = np.concatenate([qpos_oracle[:34],qpos_oracle[34:41],qpos_oracle[45:47], qpos_oracle[47:49], qpos_oracle[51:], qpos_oracle[49:51], qpos_oracle[41:45]])
        vis_G1 = vis.robot(urdf_G1,qpos=joint_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=physics.traj_state_trans[i], rot=physics.traj_state_rot[i])
        frame_vis += vis_G1


    all_vis.append(frame_vis)
    
vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_physics")