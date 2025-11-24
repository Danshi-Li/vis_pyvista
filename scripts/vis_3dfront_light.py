import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
import trimesh as tm
import numpy as np
import torch
import json
from tqdm import tqdm
from gx_utils.file_manager import load_scene
from gx_utils.dtype import ID,ListPlan,ListTask,ListScene,ListPhysics
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
scene_idx = 0

scene_path = '/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/sim/render/3dfront_debug/example11/0/light_layout_0.h5'
scenes = ListScene.load_h5_list(scene_path)
scene = scenes[scene_idx]
vis = Vis()
all_vis = []
for i in range(1):
    frame_vis = []
    for table in tqdm(list(scene.obj_dict.values())):
        table_T = table.pose
        table_trans = deepcopy(table_T[:3,3])
        table_rot = table_T[:3,:3]
        radius = table.radius
        color = 'blue' if table.cate == 'wall' else 'green'
        vis_table = vis.sphere(radius=radius,trans=table_trans, color=color)
        frame_vis += vis_table
    all_vis.append(frame_vis)
vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/3dfront_light")