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

from vis_pyvista.utils import (
    to_numpy,
    to_torch,
    to_number,
    rm_r,
    safe_copy,
    serialize_item,
    gen_uuid,
)
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from gx_utils.file_manager import GX_STORAGE_PATH
HOME_POSE = np.zeros(65)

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

vis = Vis()
urdf = f"{GX_STORAGE_PATH}/asset/robot/galbot_one_golf/galbot_one_golf_sharpa.urdf"
spheres = load_yaml(f'{GX_STORAGE_PATH}/asset/robot/galbot_one_golf/collision_spheres/galbot_sharpa.yml')['collision_spheres']
frames = []
import pdb;pdb.set_trace()
robot = PinRobotModel(urdf)
for i in range(10):
    qpos = np.array(HOME_POSE) + 0.1*i

    all_vis = []
    vis_robot = vis.robot(urdf,qpos=qpos,mesh_type='visual', opacity=0.8)
    all_vis += vis_robot
    
    poses = robot.fk_mesh(qpos, mode='visual')
    all_mesh_names = [robot.meshes['visual'][i][1]['path'].split('/')[-1][:-4] for i in range(len(robot.meshes['visual']))]

    geom_objects = robot.visual_model.geometryObjects
    link_names = ['_'.join(g.name.split('_')[:-1]) for g in geom_objects]
    all_mesh_names = [g.meshPath.split('/')[-1].split('.')[0] for g in geom_objects]
    for l in spheres.keys():
        if not l in link_names:
            continue
        # if l in ['left_thumb_MC']:
        #     link_T, link_R = robot.fk_link(qpos, link=l)
        #     # x,y,z = red,green,blue
        #     vis_link_frame = vis.pose(trans=link_T, rot=link_R)
        #     all_vis += vis_link_frame
        mesh_idx = link_names.index(l)
        trans, rot = poses[mesh_idx]
        if spheres[l] is not None:
            for item in spheres[l]:
                vis_skeleton_link = vis.sphere(trans=trans+np.einsum('ab, b -> a',rot,np.array(item['center'])),radius=np.array(item['radius']))
                all_vis += vis_skeleton_link
    frames.append(all_vis)

vis.save(frames,"/mnt/home/lidanshi/Visualization/output/niangao_collision")