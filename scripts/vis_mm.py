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
from scipy.spatial.transform import Rotation as R
robot_config = get_robot_cfg("G1")
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof.urdf"
robot = PinRobotModel(urdf_G1)
blend_frame_num = 36


mm_path = '/DATA/disk0/GalbotVLA/motion_matching/storage/data/mm_stitch_v8/00000_example18383.npz'
# mm_root = '/DATA/disk0/GalbotVLA/motion_matching/storage/data/mm_stitch_v8/'
# mm_fname = random.choice(os.listdir(mm_root))
# mm_path =f'{mm_root}/{mm_fname}'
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
mm_cmd = traj['mm_cmd']
# table = pa.read_table(traj_path)
# mm_cmd = np.vstack(table.column('action').to_pandas())[:,:4]
# planner_qpos = np.vstack(table.column('observation.state').to_pandas())
# planner_rpos = np.vstack(table.column('observation.priv_state').to_pandas())


import pdb;pdb.set_trace()

vis = Vis()
all_vis = []
mm_indices = range(len(mm['qpos']))
for i in tqdm(mm_indices):
    frame_vis = []
    urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof.urdf"
    qpos =mm['qpos'][i]
    joint_qpos = qpos[7:]
    mm_trans = qpos[:3]

    tabletop_param = None
    for table in scene.obj_dict.values():
        if 'collision_free' in table.name:
            continue
        if isinstance(table, Mesh):
            table_T = table.pose
            color = 'red' if not 'collision_free' in table.name else None
            if table.name == 'target':
                color = 'cyan'
                table_T = physics.obj_pose[max(0,i-(len(mm_indices)-len(physics.obj_pose))),target_obj_idx]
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


    if i < len(planner_rpos)+blend_frame_num:
        plan_qpos = np.concatenate([
            planner_rpos[min(i,len(planner_rpos)-1)],
            # planner_qpos[i, 4:-1]
            planner_qpos[min(i,len(planner_rpos)-1)]
        ])
        vis_plan = vis.robot(urdf_G1,qpos=plan_qpos[7:],mesh_type='visual', opacity=0.8,unpack=False, trans=plan_qpos[:3], rot=quat2rot(plan_qpos[3:7]), color='blue')
        vis_mm = vis.robot(urdf_G1,qpos=joint_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=mm_trans, rot=quat2rot(qpos[3:7]), color='yellow')
    else:
        i_phy = max(i - len(planner_rpos)-blend_frame_num, 0)
        plan_qpos = np.concatenate([physics.traj_state[i_phy, :22], physics.traj_state[i_phy, 34:41]])

        delta_trans = planner_rpos[len(planner_rpos)-1, :3] - physics.traj_state_trans[0]
        delta_rot = np.einsum('ab,bc->ac', quat2rot(planner_rpos[len(planner_rpos)-1, 3:7]), physics.traj_state_rot[0].T)
        delta_rot = euler2rot(np.array([0,0,rot2euler(delta_rot)[2]]))

        trans = physics.traj_state_trans[i_phy] + delta_trans
        manip_statrt_trans = planner_rpos[len(planner_rpos)-1, :3]
        trans = np.einsum('ab,b->a', delta_rot, trans.copy()-manip_statrt_trans) + manip_statrt_trans
        rot = np.einsum('ab,bc->ac', delta_rot, physics.traj_state_rot[i_phy])
        # rot = physics.traj_state_rot[i_phy]
        vis_plan = vis.robot(urdf_G1,qpos=plan_qpos+joint_qpos*0,mesh_type='visual', opacity=1.0,unpack=False, trans=trans, rot=rot, color='blue')
        vis_mm = vis.robot(urdf_G1,qpos=joint_qpos*0+plan_qpos,mesh_type='visual', opacity=1.0,unpack=False, trans=mm_trans, rot=quat2rot(qpos[3:7]), color='yellow')
    
    frame_vis += vis_plan
    frame_vis += vis_mm
    all_vis.append(frame_vis)

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/example_mm")