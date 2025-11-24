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
from sim_data_gen.G1.robot_cfg import G1_HOME_POSE2, STANDING_PELVIS_HEIGHT
G1_HOME_POSE = G1_HOME_POSE2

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
urdf = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
spheres = load_yaml(f'{GX_STORAGE_PATH}/asset/robot/G1/collision_spheres/G1_inspire.yml')['collision_spheres']
frames = []
for i in range(1):
    qpos = np.array(G1_HOME_POSE)

    all_vis = []
    vis_robot = vis.robot(urdf,qpos=qpos,mesh_type='visual', opacity=0.4)
    all_vis += vis_robot
    robot = PinRobotModel(urdf)
    poses = robot.fk_mesh(qpos, mode='visual')
    all_mesh_names = [robot.meshes['visual'][i][1]['path'].split('/')[-1][:-4] for i in range(len(robot.meshes['visual']))]

    geom_objects = robot.visual_model.geometryObjects
    link_names = ['_'.join(g.name.split('_')[:-1]) for g in geom_objects]
    all_mesh_names = [g.meshPath.split('/')[-1].split('.')[0] for g in geom_objects]
    for l in spheres.keys():
        if not l in link_names:
            print(l)
            continue
        mesh_idx = link_names.index(l)
        trans, rot = poses[mesh_idx]
        for item in spheres[l]:
            vis_skeleton_link = vis.sphere(trans=trans+np.einsum('ab, b -> a',rot,np.array(item['center'])),radius=np.array(item['radius']))
            all_vis += vis_skeleton_link
    frames.append(all_vis)

vis.save(frames,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/G1_collision")