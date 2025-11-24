import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
from typing import Optional, Union, Dict, List
import trimesh as tm
import numpy as np
import pyarrow.parquet as pa
import torch
import json
from transforms3d.quaternions import mat2quat, quat2mat
import yaml
from yaml import Loader
from tqdm import tqdm
import random
HAND_HOME_QPOSE = np.zeros(12)
HAND_HOME_QPOSE[-4] = 1.3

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
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"  #g1_29dof.urdf"
robot = PinRobotModel(urdf_G1)
blend_frame_num = 36


# mm_path = '/DATA/disk0/GalbotVLA/motion_matching/storage/data/mm_stitch_v8/00000_example18383.npz'
mm_root = '/DATA/disk0/GalbotVLA/motion_matching/storage/data/mm_stitch_v8/'
mm_fname = random.choice(os.listdir(mm_root))
mm_path =f'{mm_root}/{mm_fname}'
print(mm_path)
mm = np.load(mm_path, allow_pickle=True)
traj_path = str(mm['traj_path'])
physics_path = str(mm['physics_path'])
physics = ListPhysics.load_h5_list(physics_path)[0]
scene_path = physics_path.replace('physics','scene').replace('_full','_grasp')
scene = ListScene.load_h5_list(scene_path)[0]
target_obj_idx = physics.obj_names.index("target")

traj = np.load(traj_path, allow_pickle=True)

planner_qpos = traj['qpos'][:,7:]
planner_rpos =  traj['qpos'][:,:7]

frame_id_pregrasp = (physics.traj_state[:,-1]==0).sum() + (len(mm['qpos'])-len(physics.traj_state))
frame_id_pregrasp_in_physics = frame_id_pregrasp - len(planner_rpos)-blend_frame_num
# calculate eef pose in both planned traj and tracked traj.
planned_pregrasp_qpos = physics.traj_state[frame_id_pregrasp_in_physics]
matched_pregrasp_qpos =np.concatenate([mm['qpos'][frame_id_pregrasp, 7:29], HAND_HOME_QPOSE, mm['qpos'][frame_id_pregrasp, 29:36], physics.traj_state[frame_id_pregrasp_in_physics, -12:]])
planned_fk_mat = np.eye(4)
matched_fk_mat = np.eye(4)
planned_root_mat = np.eye(4)
matched_root_mat = np.eye(4)
# TODO: this dynamically changes in the squeeze progress
obj2hand = physics.obj2hand[0]

fk_planned = robot.fk_link(planned_pregrasp_qpos, link='R_hand_base_link')
fk_matched = robot.fk_link(matched_pregrasp_qpos, link='R_hand_base_link')
planned_fk_mat[:3,3] = fk_planned[0]
planned_fk_mat[:3,:3] = fk_planned[1]
matched_fk_mat[:3,3] = fk_matched[0]
matched_fk_mat[:3,:3] = fk_matched[1]
planned_fk_mat = np.einsum('ab,bc->ac', planned_fk_mat, obj2hand)
matched_fk_mat = np.einsum('ab,bc->ac', matched_fk_mat, obj2hand)
planned_root_mat[:3,:3] = physics.traj_state_rot[frame_id_pregrasp_in_physics]
planned_root_mat[:3,3] = physics.traj_state_trans[frame_id_pregrasp_in_physics]
matched_root_mat[:3,:3] = quat2rot(mm['qpos'][frame_id_pregrasp, 3:7])
matched_root_mat[:3,3] = mm['qpos'][frame_id_pregrasp, :3]
stitched_root_mat = matched_root_mat.copy()
stitched_root_mat[:3,:3] = euler2rot(np.array([rot2euler(planned_root_mat[:3,:3])[0], rot2euler(planned_root_mat[:3,:3])[1], rot2euler(matched_root_mat[:3,:3])[2]]))
planned_eef_pose = np.einsum('ab,bc->ac', planned_root_mat, planned_fk_mat)
matched_eef_pose = np.einsum('ab,bc->ac', matched_root_mat, matched_fk_mat)
stitched_eef_pose = np.einsum('ab,bc->ac', stitched_root_mat, planned_fk_mat)

# Transform table and object accordingly.
delta_table_trans = stitched_eef_pose[:3,3] - planned_eef_pose[:3,3]
# delta_table_trans[2] = 0
# Transform table and object accordingly.
# delta_table_rot = np.einsum('ab,bc->ac', stitched_eef_pose[:3,:3], planned_eef_pose[:3,:3].T)

last_obj_T = physics.obj_pose[0,target_obj_idx].copy()
last_obj_T[:3,3] = last_obj_T[:3,3] + delta_table_trans
last_obj_T[:3,:3] = stitched_eef_pose[:3,:3]
vis = Vis()
all_vis = []
mm_indices = range(len(mm['qpos']))
target_poses = []
for i in tqdm(mm_indices):
    frame_vis = []
    # edit mm['qpos'] so as to rectify the orientation of torso in align with physics traj.
    if i >= frame_id_pregrasp:
        i_phy = max(i - len(planner_rpos)-blend_frame_num, 0)
        mm_rot_euler = rot2euler(quat2rot(mm['qpos'][i,3:7]))
        plan_rot_euler = rot2euler(physics.traj_state_rot[i_phy])
        rectified_rot_mat = euler2rot(np.array([plan_rot_euler[0], plan_rot_euler[1],mm_rot_euler[2]]))
        mm['qpos'][i, 3:7] = mat2quat(rectified_rot_mat)
    qpos = mm['qpos'][i]
    joint_qpos = qpos[7:]
    mm_trans = qpos[:3]

    for table in scene.obj_dict.values():
        if 'collision_free' in table.name:
            continue
        if isinstance(table, Mesh):
            table_T = table.pose
            color = 'red' if not 'collision_free' in table.name else None
            if table.name == 'target':
                color = 'cyan'
                table_T = (physics.obj_pose[max(0,i-(len(mm_indices)-len(physics.obj_pose))),target_obj_idx]).copy()
                # apply transformation
                if i < frame_id_pregrasp:
                    table_trans = last_obj_T[:3,3]
                    table_rot = last_obj_T[:3,:3]
                else:
                    i_phy = max(i - len(planner_rpos)-blend_frame_num, 0)
                    plan_qpos = physics.traj_state[i_phy]
                    curr_hand_rf = robot.fk_link(plan_qpos, link='R_hand_base_link')
                    curr_hand_wf = np.eye(4)
                    curr_hand_wf[:3,3] = np.einsum('ab,b->a', quat2rot(mm['qpos'][i, 3:7]), curr_hand_rf[0]) + mm['qpos'][i, :3]
                    curr_hand_wf[:3,:3] = np.einsum('ab,bc->ac', quat2rot(mm['qpos'][i, 3:7]), curr_hand_rf[1])
                    obj2hand = physics.obj2hand[np.clip(i_phy-(physics.traj_state[:,-1]==0).sum(), 0, len(physics.obj2hand)-1)]
                    curr_obj_wf = np.einsum('ab,bc->ac', curr_hand_wf, obj2hand)
                    table_trans = curr_obj_wf[:3,3]
                    table_rot = curr_obj_wf[:3,:3]
            else:
                # apply transformation
                table_trans = deepcopy(table_T[:3,3]) + delta_table_trans
                table_rot = table_T[:3,:3]
            
            table_scale = table.scale * physics.rescale_table_factor
            
            vis_table = vis.mesh(path=table.path.replace("/scene_cfg/tabletop/../../","/"),scale=table_scale,trans=table_trans,rot=table_rot, color=color)
            frame_vis += vis_table

    if i < len(planner_rpos)+blend_frame_num:
        plan_qpos = np.concatenate([
            planner_rpos[min(i,len(planner_rpos)-1)],
            planner_qpos[min(i,len(planner_rpos)-1)]
        ])
        vis_plan = vis.robot(urdf_G1,qpos=np.concatenate([plan_qpos[7:29], HAND_HOME_QPOSE, plan_qpos[29:36], HAND_HOME_QPOSE]),mesh_type='visual', opacity=0.8,unpack=False, trans=plan_qpos[:3], rot=quat2rot(plan_qpos[3:7]), color='blue')
        vis_mm = vis.robot(urdf_G1,qpos=np.concatenate([joint_qpos[:22], HAND_HOME_QPOSE, joint_qpos[22:], HAND_HOME_QPOSE]),mesh_type='visual', opacity=1.0,unpack=False, trans=mm_trans, rot=quat2rot(qpos[3:7]), color='yellow')
    else:
        i_phy = max(i - len(planner_rpos)-blend_frame_num, 0)
        plan_qpos = physics.traj_state[i_phy]
        plan_qpos = np.concatenate([plan_qpos[:34],plan_qpos[34:41],plan_qpos[45:47], plan_qpos[47:49], plan_qpos[51:], plan_qpos[49:51], plan_qpos[41:45]])

        delta_trans = planner_rpos[len(planner_rpos)-1, :3] - physics.traj_state_trans[0]
        delta_rot = np.einsum('ab,bc->ac', quat2rot(planner_rpos[len(planner_rpos)-1, 3:7]), physics.traj_state_rot[0].T)
        delta_rot = euler2rot(np.array([0,0,rot2euler(delta_rot)[2]]))

        trans = physics.traj_state_trans[i_phy] + delta_trans
        manip_statrt_trans = planner_rpos[len(planner_rpos)-1, :3]
        trans = np.einsum('ab,b->a', delta_rot, trans.copy()-manip_statrt_trans) + manip_statrt_trans
        rot = np.einsum('ab,bc->ac', delta_rot, physics.traj_state_rot[i_phy])
        # rot = physics.traj_state_rot[i_phy]
        vis_plan = vis.robot(urdf_G1,qpos=plan_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=trans, rot=rot, color='blue')
        vis_mm = vis.robot(urdf_G1,qpos=plan_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=mm_trans, rot=quat2rot(qpos[3:7]), color='yellow')
    
    frame_vis += vis_plan
    frame_vis += vis_mm
    all_vis.append(frame_vis)

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_mm")
