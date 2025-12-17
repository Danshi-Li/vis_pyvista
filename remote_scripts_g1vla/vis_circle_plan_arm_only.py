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
from gx_utils.dtype import ID,ListPlan,ListTask,ListScene,ListPlan,ListPhysics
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

scene_uid = sorted(os.listdir(f'{GX_STORAGE_PATH}/sim/plan/3dfront_reach/'))[0]
scene_uid = 'example0'

plan_path = f'{GX_STORAGE_PATH}/sim/plan/3dfront_reach/{scene_uid}/0/plan.h5'
plans = ListPlan.load_h5_list(plan_path)
for i in range(len(plans)):
    if plans[i].id_scene.index==0:
        plan=plans[i]
        break


scene_path = f'{GX_STORAGE_PATH}/sim/scene/3dfront_reach/{scene_uid}/0/scene.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[plan.id_scene.index]
task_path = f'{GX_STORAGE_PATH}/sim/task/3dfront_reach/{scene_uid}/0/task.h5'
tasks = ListTask.load_h5_list(task_path)
task = tasks[plan.id_task.index]
vis = Vis()
all_vis = []
for i in tqdm(range(len(plan.traj[0]))):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/right_arm.urdf"
    qpos =plan.traj[0][i]
    # frame_poses = plan.obj_pose[i]
    obj_keys = [k for k in scene.obj_dict.keys()]


    # table = scene.get_obj_by_name('asset')[0]
    # table_in_obj_keys = obj_keys.index(table.uuid) 
    # table_in_obj_keys = table_in_obj_keys #- (table_in_obj_keys>ground_in_obj_keys)
    # table_T = table.pose
    # table_trans = deepcopy(table_T[:3,3])
    # table_rot = table_T[:3,:3]
    # table_scale = table.scale
    # vis_table = vis.mesh(path=table.path,scale=table_scale,trans=table_trans,rot=table_rot)
    # frame_vis += vis_table

    qpos = np.concatenate([qpos[:7],qpos[11:13], qpos[13:15], qpos[17:], qpos[15:17], qpos[7:11]])
    vis_G1 = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=np.array([0,0,0]), rot=task.goal_rot)
    frame_vis += vis_G1


    all_vis.append(frame_vis)
    
vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_plan_arm_only")