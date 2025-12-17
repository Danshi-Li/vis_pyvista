import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
import trimesh as tm
import numpy as np
import torch
import json
import glob
from tqdm import tqdm
import random
from pathlib import Path
from vis_pyvista.utils import quaternion_to_matrix
from vis_pyvista.vis_save import Vis
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *
from gx_utils.dtype import *
from gx_utils.robot.robot_model.pin_model import PinRobotModel
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"  #g1_29dof.urdf"
robot = PinRobotModel(urdf_G1)
asset_rot = np.array([
            [1,0,0],
            [0,0,-1],
            [0,1,0]
        ])

easj_traj_list = json.load(open('/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/circle_cluster/easy_trajs.json'))
mm_root = '/DATA/disk0/GalbotVLA/motion_matching/storage/data/loco_grasp_v8/'
while True:
    mm_fname = random.choice(easj_traj_list)
    # mm_fname = 'v8_mm_command_2_scene_00593e46-062e-4bdd-8ee9-1043387c40f4_modified@000005@example18766.npz'
    mm_path =f'{mm_root}/{mm_fname}'
    print(mm_path)
    mm = np.load(mm_path, allow_pickle=True)
    traj = mm['traj_robot_matched']
    scene_obj_dict = mm['scene_obj_dict'][None][0]
    for v in scene_obj_dict.values():
        if not v.name == 'target':
            scene_name = v.path.split('3dfront/rooms/')[-1].split('/')[0]
        if v.name == 'supporting_surface':
            table_path = v.path
        if v.name == 'target':
            target_obj_id = v.path.split('/')[-7]
    break
print(mm_path)
scene_uid = mm_path.split("@")[-1].split('.')[0]
physics_path = f'/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/sim/physics/v6_full/{scene_uid}/0/physics.h5'
physics_data = ListPhysics.load_h5_list(physics_path)[0]
stage_color_dict = {
    0: 'red',
    1: 'orange',
    2: 'yellow',
    3: 'green',
    4: 'cyan',
    5: 'blue',
}
room_dir = f"/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/3dfront/rooms/{scene_name}"
with open(f'{room_dir}/manifest.json', 'r') as f:
    room_cfg = json.load(f)

def get_mesh(path: Path):
    mesh = tm.load(path, force='mesh')
    mesh.remove_degenerate_faces()
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    mesh.vertices = np.stack([(x, -z, y) for (x,y,z) in mesh.vertices.view(np.ndarray)]) # to world pos
    return mesh
skip_obstacles = []
load_mesh_flag = 1
vis = Vis()
all_vis = []
for i in tqdm(range(len(traj))):
    frame_vis = []

    for obj_dict in room_cfg:
        mesh_path = f'{room_dir}/mesh/{obj_dict["obj"]}'
        if not mesh_path.split('/')[-1] == table_path.split('/')[-1]:
            continue
            if load_mesh_flag:
                mesh = get_mesh(mesh_path)
                vertices = mesh.vertices
                # filter floor and ceil and extremely large objs
                size = np.linalg.norm(vertices.max(0) - vertices.min(0))
                z_range = vertices[:,2].max() - vertices[:,2].min()
                if vertices[:, 2].max() < 0.1 or vertices[:, 2].min() > 2.3 or size > 20:
                    skip_obstacles.append(mesh_path)
                    continue
            elif mesh_path in skip_obstacles:
                continue
            vis_obstacle = vis.mesh(path=mesh_path,color='black',rot=asset_rot, opacity=0.4)
            frame_vis += vis_obstacle
    
    for table in scene_obj_dict.values():
        if 'collision_free' in table.name:
            continue
        if isinstance(table, Mesh):
            table_T = table.pose
            color = 'red' if not 'collision_free' in table.name else None
            if table.name == 'target':
                color = 'cyan'
                table_T = mm['traj_target_obj'][i]
                table_trans = table_T[:3,3]
                table_rot = table_T[:3,:3]
                obj_T = table_T[:3,3]
                obj_R = table_T[:3,:3]
                table_scale = table.scale
                vis_table = vis.mesh(path=table.path.replace("/scene_cfg/tabletop/../../","/"),scale=table_scale,trans=table_trans,rot=table_rot, color=color)
                frame_vis += vis_table
            else:
                # apply transformation
                table_trans = table.trans
                table_rot = table.rot
                table_scale = table.scale
                table_pieces = glob.glob(table.path.replace('.obj','ConvexHulls/*.obj'))
                for piece in table_pieces:
                    assert os.path.exists(piece)
                    vis_obstacle = vis.mesh(path=piece,color='red',rot=table_rot, trans=table_trans, opacity=1.0, scale=table_scale)
                    frame_vis += vis_obstacle

    vis_mm = vis.robot(urdf_G1,qpos=traj[i,7:],mesh_type='visual', opacity=1.0,trans=traj[i,:3], rot=quat2rot(traj[i,3:7]), color=stage_color_dict[mm['traj_flags'][i]])
    
    obj2hand = physics_data.obj2hand[0]
    ik_R = np.einsum('ab,bc->ac', obj_R, obj2hand[:3,:3].T)
    ik_T = np.einsum('ab,b->a', obj_R, -np.einsum('ab,b->a', obj2hand[:3,:3].T, obj2hand[:3,3])) + obj_T
    vis_ik = vis.pose(trans=ik_T, rot=ik_R)
    frame_vis += vis_ik
    frame_vis += vis_mm
    all_vis.append(frame_vis)
    load_mesh_flag = 0

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/loco_grasp")
