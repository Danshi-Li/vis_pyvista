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

# example_linearplan id=6e38ed43-7ecd-4099-9a75-0fbfac585f6d
scene_uid = sorted(os.listdir(f'{GX_STORAGE_PATH}/sim/plan/broader_filtered/'))[9]


plan_path = f'{GX_STORAGE_PATH}/sim/plan/broader/{scene_uid}/0/plan.h5'
plans = ListPlan.load_h5_list(plan_path)
plan = plans[0]
scene_path = f'{GX_STORAGE_PATH}/sim/scene/broader/{scene_uid}/0/scene.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[plan.id_scene.index]
vis = Vis()
all_vis = []
grasp_path = scene.grasp_path
grasp = np.load(grasp_path,allow_pickle=True)[None][0]
grasp_qpos = grasp['grasp_qpos']
interested_obj_name = grasp['scene_cfg']['interest_obj_name']

table = scene.get_obj_by_name('table')[0]
table_T = table.pose
table_trans = deepcopy(table_T[:3,3])
table_rot = table_T[:3,:3]
table_scale = table.scale

obj = scene.get_obj_by_name('target')[0]
obj_T = obj.pose

sofa = scene.get_obj_by_name('sofa')[0]
sofa_T = sofa.pose
sofa_path = sofa.path

shelf = scene.get_obj_by_name('shelf')[0]
shelf_T = shelf.pose
shelf_path = shelf.path

print(table.pose)
for i in tqdm(range(len(plan.traj[0]))):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
    qpos =plan.traj[0][i]
    obj_keys = [k for k in scene.obj_dict.keys()]

    ground_in_obj_keys = obj_keys.index(scene.get_obj_by_name('ground')[0].uuid)

    vis_table = vis.mesh(path=table.path,scale=table_scale,trans=table_trans,rot=table_rot)
    frame_vis += vis_table

    # qpos = np.concatenate([qpos[:34],qpos[34:41],qpos[45:47], qpos[47:49], qpos[51:], qpos[49:51], qpos[41:45]])
    # vis_G1_init = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=0.8,unpack=False, color='green')
    # frame_vis += vis_G1_init
    vis_G1_oracle = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=0.8,unpack=False)
    frame_vis += vis_G1_oracle

    mesh_path = os.path.join('/DATA/disk0/Workspace/Dexonomy-private',grasp['scene_cfg']['scene'][interested_obj_name]['file_path'])
    vis_mesh = vis.mesh(path=mesh_path,scale=grasp['scene_cfg']['scene'][interested_obj_name]['scale'][0],trans=obj_T[:3,3],rot=obj_T[:3,:3], opacity=1.0, color='grey')
    frame_vis += vis_mesh

    # visualize sofa
    vis_sofa = vis.mesh(path=sofa_path,scale=sofa.scale,trans=sofa_T[:3,3],rot=sofa_T[:3,:3])
    frame_vis += vis_sofa

    # visualize shelf
    vis_shelf = vis.mesh(path=shelf_path,scale=shelf.scale,trans=shelf_T[:3,3],rot=shelf_T[:3,:3], opacity=0.2)
    frame_vis += vis_shelf

    all_vis.append(frame_vis)

    

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_plan")