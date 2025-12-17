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

scene_uid = sorted(os.listdir(f'{GX_STORAGE_PATH}/sim/physics/broader/'))[70]
print(scene_uid)    # 3e578603-98d3-4795-8cf2-0c77a495d25c

physics_path = f'{GX_STORAGE_PATH}/sim/physics/broader/{scene_uid}/0/physics.h5'
# physics_path = '/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/sim/eval/02c9d5e9-c428-4fa1-8d0c-36b81fe8bd7c/0/2025-06-28-16-15-39/physics_0.h5'
physicss = ListPhysics.load_h5_list(physics_path)
physics = physicss[0]


scene_path = f'{GX_STORAGE_PATH}/sim/scene/broader/{scene_uid}/0/scene.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[physics.id_scene.index]
task_path = f'{GX_STORAGE_PATH}/sim/task/broader/{scene_uid}/0/task.h5'
tasks = ListTask.load_h5_list(task_path)
task = tasks[physics.id_task.index]
vis = Vis()
all_vis = []
grasp_path = scene.grasp_path.replace('/raid/danshili/Workspace/Dexonomy', '/DATA/disk0/Workspace/Dexonomy-private').replace('succgrasp','graspdata')
grasp = np.load(grasp_path,allow_pickle=True)[None][0]
grasp_qpos = grasp['grasp_qpos']
interested_obj_name = grasp['scene_cfg']['interest_obj_name']

mesh_path = os.path.join('/DATA/disk0/Workspace/Dexonomy-private/',grasp['scene_cfg']['scene'][interested_obj_name]['file_path']).replace('simplified.obj','genesis.obj')
print(grasp['scene_cfg']['scene'][interested_obj_name]['scale'])
# 
for i in tqdm(range(len(physics.traj_state))):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
    qpos =physics.traj_state[i]
    qpos_oracle = physics.traj_command[i]
    frame_poses = physics.obj_pose[i]
    obj_keys = [k for k in scene.obj_dict.keys()]

    ground_in_obj_keys = obj_keys.index(scene.get_obj_by_name('ground')[0].uuid)

    table = scene.get_obj_by_name('table')[0]
    table_in_obj_keys = obj_keys.index(table.uuid) 
    table_in_obj_keys = table_in_obj_keys - (table_in_obj_keys>ground_in_obj_keys)
    table_T = frame_poses[table_in_obj_keys]
    table_trans = deepcopy(table_T[:3,3])
    table_rot = table_T[:3,:3]
    table_scale = table.scale
    vis_table = vis.mesh(path=table.path.replace('/raid/danshili/GalbotVLA/galbot_vla/src/sim_data_gen/storage',GX_STORAGE_PATH),scale=table_scale,trans=table_trans,rot=table_rot)
    frame_vis += vis_table

    qpos = np.concatenate([qpos[:34],qpos[34:41],qpos[45:47], qpos[47:49], qpos[51:], qpos[49:51], qpos[41:45]])
    # qpos_oracle = np.concatenate([qpos_oracle[:34],qpos_oracle[34:41],qpos_oracle[45:47], qpos_oracle[47:49], qpos_oracle[51:], qpos_oracle[49:51], qpos_oracle[41:45]])
    vis_G1_oricle = vis.robot(urdf_G1,qpos=qpos_oracle,mesh_type='visual', opacity=0.8,unpack=False, color='green')
    frame_vis += vis_G1_oricle
    vis_G1 = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=np.array([0,0,0]), rot=task.goal_rot)
    frame_vis += vis_G1

    obj = scene.get_obj_by_name('target')[0]
    obj_in_obj_keys = obj_keys.index(obj.uuid) 
    obj_in_obj_keys = obj_in_obj_keys - (obj_in_obj_keys>ground_in_obj_keys)
    obj_T = frame_poses[obj_in_obj_keys]
    
    vis_mesh = vis.mesh(path=mesh_path,scale=grasp['scene_cfg']['scene'][interested_obj_name]['scale'][0],trans=obj_T[:3,3],rot=obj_T[:3,:3], opacity=1.0, color='grey')
    frame_vis += vis_mesh

    # visualize sofa
    sofa = scene.get_obj_by_name('sofa')[0]
    sofa_in_obj_keys = obj_keys.index(sofa.uuid) 
    sofa_in_obj_keys = sofa_in_obj_keys - (sofa_in_obj_keys>ground_in_obj_keys)
    sofa_T = frame_poses[sofa_in_obj_keys]
    sofa_path = sofa.path.replace('/raid/danshili/GalbotVLA/galbot_vla/src/sim_data_gen/storage',GX_STORAGE_PATH)
    vis_sofa = vis.mesh(path=sofa_path,scale=sofa.scale,trans=sofa_T[:3,3],rot=sofa_T[:3,:3])
    frame_vis += vis_sofa



    # visualize shelf
    shelf = scene.get_obj_by_name('shelf')[0]
    shelf_in_obj_keys = obj_keys.index(shelf.uuid) 
    shelf_in_obj_keys = shelf_in_obj_keys - (shelf_in_obj_keys>ground_in_obj_keys)
    shelf_T = frame_poses[shelf_in_obj_keys]
    shelf_path = shelf.path.replace('/raid/danshili/GalbotVLA/galbot_vla/src/sim_data_gen/storage',GX_STORAGE_PATH)
    vis_shelf = vis.mesh(path=shelf_path,scale=shelf.scale,trans=shelf_T[:3,3],rot=shelf_T[:3,:3], opacity=0.2)
    frame_vis += vis_shelf

    all_vis.append(frame_vis)
    
vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_physics")