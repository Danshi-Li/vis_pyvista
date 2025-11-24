import os, sys, random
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
from gx_utils.magic.mesh_pc import MeshPC
robot_config = get_robot_cfg("G1")
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
robot = PinRobotModel(urdf_G1)
import argparse
parser = argparse.ArgumentParser(description="Sample layout")
parser.add_argument("--tag_version", type=str, default='v6')
args = parser.parse_args()
tag_version = args.tag_version


scene_uids = sorted(os.listdir(f'{GX_STORAGE_PATH}/sim/physics/{args.tag_version}_full/'))
# while True:
scene_uid = random.choice(scene_uids)
# scene_uid = 'example18383'
data_idx = 0

raw_physics_path = f'{GX_STORAGE_PATH}/sim/physics/{args.tag_version}_grasp/{scene_uid}/0/physics.h5'
raw_physicss = ListPhysics.load_h5_list(raw_physics_path)
raw_physics = raw_physicss[data_idx]

physics_path = f'{GX_STORAGE_PATH}/sim/physics/{args.tag_version}_full/{scene_uid}/0/physics.h5'
physicss = ListPhysics.load_h5_list(physics_path)
physics = physicss[data_idx]
scene_path = f'{GX_STORAGE_PATH}/sim/scene/{args.tag_version}_grasp/{scene_uid}/0/scene.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[data_idx]
task_path = f'{GX_STORAGE_PATH}/sim/task/{args.tag_version}_grasp/{scene_uid}/0/task.h5'
tasks = ListTask.load_h5_list(task_path)
task = tasks[data_idx]
    # if 'orange' in task.grasp_path:
    #     break
print(scene_uid)
print(physics_path)
print(task.grasp_path)
target_obj_idx = physics.obj_names.index("target")



# asset_rot = np.array([
#                         [1,0,0],
#                         [0,0,-1],
#                         [0,1,0]
#                     ])
# coll_scene = Scene()
# for table in scene.obj_dict.values():
#     if 'collision_free' in table.name or table.name == 'target':
#         continue
#     if isinstance(table, Mesh):
#         table.scale[1] = table.scale[1] * physics.rescale_table_factor
#         coll_scene.add_obj(table)

# physics.traj_state[:len(raw_physics.traj_state)] = raw_physics.traj_state
# mesh_pc = MeshPC(N=None, dist=0.025)
# pc = mesh_pc.get_full_pc(
#         coll_scene,
#         separate=False,
#     )
vis = Vis()
all_vis = []
for i in tqdm(range(len(physics.traj_state))):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
    qpos =physics.traj_state[i]
    target_pose = physics.target_traj[i]

#     coll, _ = robot.check_collision(
#                         collision_spheres=robot_config.collision_sphere, 
#                         collision_ignore=robot_config.collision_ignore, 
#                         qpos=physics.traj_state[i], 
#                         pc=pc, 
#                         thresh=0.01, 
#                         table_only=True,
#                         root_trans=physics.traj_state_trans[i],
#                         root_rot=physics.traj_state_rot[i]
#                         )
#     if coll:
#         print(i)

    # visualize fitted tabletop
    tabletop_param = None
    for table in scene.obj_dict.values():
        if 'collision_free' in table.name:
            continue
        if isinstance(table, Mesh):
            table_T = table.pose
            color = 'red' if not 'collision_free' in table.name else None
            if table.name == 'target':
                color = 'cyan'
                table_T = physics.obj_pose[i,target_obj_idx]
            else:
                if tabletop_param is None:
                    table_mesh = tm.load(table.path)
                    asset_rot = np.array([
                        [1,0,0],
                        [0,0,-1],
                        [0,1,0]
                    ])
                    vertices = np.einsum('ab, nb -> na', asset_rot, table_mesh.vertices)
                    tabletop_z = vertices[:,2].max() * table.scale[1] * physics.rescale_table_factor
                    table_mean = (vertices.max(axis=0)+vertices.min(axis=0))/2
                    table_range = vertices.max(axis=0)-vertices.min(axis=0)
                    tabletop_x = table_mean[0]
                    tabletop_y = table_mean[1]
                    table_range_x = table_range[0]
                    table_range_y = table_range[1]

                    tabletop_param = 1
                    

            table_trans = deepcopy(table_T[:3,3])
            table_rot = table_T[:3,:3]
            table_scale = table.scale * physics.rescale_table_factor
            
            vis_table = vis.mesh(path=table.path.replace("/scene_cfg/tabletop/../../","/"),scale=table_scale,trans=table_trans,rot=table_rot, color=color)
            frame_vis += vis_table
        elif isinstance(table, Box):
            table_T = table.pose
            table_trans = deepcopy(table_T[:3,3])
            table_rot = table_T[:3,:3]
            table_scale = table.size
            vis_table = vis.box(scale=table_scale,trans=table_trans, rot=table_rot, color='yellow')
            frame_vis += vis_table

    # visualize tabletop surface
    
    vis_tabletop = vis.box(scale=np.array([table_range_x,table_range_y,0.001])*1.2, trans=np.array([tabletop_x, tabletop_y, tabletop_z]), opacity=0.8, color='black')
    frame_vis += vis_tabletop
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
        vis_target_box = vis.box(scale=box_scale, trans=target_pose[:3,3], rot=target_pose[:3,:3], color='black')
        frame_vis += vis_target_box
    else:
        joint_qpos = qpos
        joint_qpos = np.concatenate([joint_qpos[:34],joint_qpos[34:41],joint_qpos[45:47], joint_qpos[47:49], joint_qpos[51:], joint_qpos[49:51], joint_qpos[41:45]])
        vis_G1 = vis.robot(urdf_G1,qpos=joint_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=physics.traj_state_trans[i], rot=physics.traj_state_rot[i])
        frame_vis += vis_G1

        box_scale = np.array([0.05,0.05,0.05])
        vis_target_box = vis.box(scale=box_scale, trans=target_pose[:3,3], rot=target_pose[:3,:3], color='black')
        frame_vis += vis_target_box

    all_vis.append(frame_vis)
    
vis.save(all_vis,f"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/{args.tag_version}_full")