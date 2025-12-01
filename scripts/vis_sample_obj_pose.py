import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
import trimesh as tm
import numpy as np
import torch
import json
from tqdm import tqdm
import random
import glob
from pathlib import Path
from vis_pyvista.utils import quaternion_to_matrix
from vis_pyvista.vis_save import Vis
from gx_utils.transform import *
from gx_utils.dtype import *

asset_rot = np.array([
            [1,0,0],
            [0,0,-1],
            [0,1,0]
        ])

pose_path = '/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/3dfront/obj_poses/dev.npy'
meta = np.load(pose_path, allow_pickle=True)[None][0]
vis = Vis()
all_vis = []
for i in range(len(meta['obj_states'])):
    vis_frame = []
    vis_furniture = vis.mesh(path=meta['furniture_path'],color='red',rot=asset_rot, opacity=1.0)
    # vis_frame += vis_furniture
    for piece in glob.glob(meta['furniture_path'].replace('.obj', 'ConvexHulls/*.obj')):
        vis_furniture_piece = vis.mesh(path=piece,color='cyan',rot=asset_rot, opacity=0.4)
        vis_frame += vis_furniture_piece
    vis_obj = vis.mesh(path=meta['obj_path'],color='yellow',trans=meta['obj_states'][i,:3],rot=quat2rot(meta['obj_states'][i,3:7]), opacity=1.0, scale=meta['obj_scale'])
    vis_frame += vis_obj
    all_vis.append(vis_frame)

vis.save(all_vis, "/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/sample_obj_pose")