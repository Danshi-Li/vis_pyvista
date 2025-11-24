import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
import trimesh as tm
import numpy as np
import torch
import json
import random
from tqdm import tqdm
from gx_utils.file_manager import load_scene
from gx_utils.dtype import ID,ListPlan,ListTask,ListScene,ListPhysics
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.dtype import *

uid_idx = random.choice(range(20))
uid = f'example{uid_idx}'
scene_idx = random.choice(range(8))

physics_path = f'{GX_STORAGE_PATH}/sim/physics/3dfront_navi/{uid}/0/physics.h5'
physicss = ListPhysics.load_h5_list(physics_path)
physics = physicss[scene_idx]
mocap_physics_path = f'{GX_STORAGE_PATH}/sim/physics/3dfront_navi/{uid}/0/physics.h5'
mocap_physicss = ListPhysics.load_h5_list(mocap_physics_path)
for i in range(len(mocap_physicss)):
    if mocap_physicss[i].id_scene.index == physics.id_scene.index:
        mocap_physics = mocap_physicss[i]
        break

scene_path = f'{GX_STORAGE_PATH}/sim/scene/3dfront_navi/{uid}/0/scene.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[physics.id_scene.index]

# light_scene_path = '/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/sim/render/3dfront_navi/example0/0/light_layout_0.h5'
# light_scenes = ListScene.load_h5_list(light_scene_path)
# light_scene = light_scenes[0]


vis = Vis()
all_vis = []
for i in tqdm(range(len(physics.traj_state))):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
    qpos =physics.traj_state[i]
    trans = physics.traj_state_trans[i]
    rot = physics.traj_state_rot[i]
    qpos[-12] = 0
    qpos[-4] = 1.3
    vis_G1 = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=trans, rot=rot)
    frame_vis += vis_G1

    mocap_qpos = mocap_physics.traj_state[i]
    mocap_qpos[-12] = 0
    mocap_qpos[-4] = 1.3
    mocap_vis_G1 = vis.robot(urdf_G1,qpos=mocap_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=trans, rot=rot, color='yellow')
    frame_vis += mocap_vis_G1
    for table in list(scene.obj_dict.values()):
        if isinstance(table, Mesh):
            table_T = table.pose
            table_trans = deepcopy(table_T[:3,3])
            table_rot = table_T[:3,:3]
            table_scale = table.scale
            color = 'blue' if table.cate == 'wall' else 'green'
            if not 'collision_free' in table.name:
                color = 'red'
                # print(table.name)
            vis_table = vis.mesh(path=table.path,scale=table_scale,trans=table_trans,rot=table_rot, color=color)
            frame_vis += vis_table
        elif isinstance(table, Box):
            table_T = table.pose
            table_trans = deepcopy(table_T[:3,3])
            table_rot = table_T[:3,:3]
            table_scale = table.size
            vis_table = vis.box(scale=table_scale,trans=table_trans, rot=table_rot, color='yellow')
            frame_vis += vis_table
        else:
            raise NotImplementedError
    #     elif 'Disk' in light.name:
    # for light in list(light_scene.obj_dict.values()):
    #     light_T = light.pose
    #     light_trans = deepcopy(light_T[:3,3])
    #     light_rot = light_T[:3,:3]
        
    #     print(light.name)
    #     if 'Cylinder' in light.name:
    #         print(light.size)
    #         vis_light = vis.box(scale=light.size,trans=light_trans, rot=light_rot, color='red')
    #     elif 'Disk' in light.name:
    #         radius = light.radius
    #         print(radius)
    #         vis_light = vis.sphere(radius=radius,trans=light_trans, color='red')
    #     else:
    #         raise NotImplementedError
    #     frame_vis += vis_light
    all_vis.append(frame_vis)
vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/3dfront_navi")