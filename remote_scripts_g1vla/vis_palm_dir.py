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
from gx_utils.dtype import ID,ListPlan,ListTask,ListScene,ListPhysics
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from copy import deepcopy
from gx_utils.file_manager import GX_STORAGE_PATH
vis = Vis()

qpos = np.zeros(53)
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ_pyvista.urdf"
pin_model = PinRobotModel(urdf_G1)
vis_G1 = vis.robot(urdf_G1,qpos=qpos,mesh_type='visual', opacity=0.4,unpack=False)
eef_pose = pin_model.fk_link(qpos, link='R_hand_base_link')
trans_link = np.array(eef_pose[0])
rot_link = np.array(eef_pose[1])
print(rot_link)


vis_cameraz = vis.arrow(trans=trans_link, rot=rot_link, axis='-x')

all_vis = vis_G1 + vis_cameraz
vis.save(all_vis,"/kpfs/danshili/Visualization/vis_pyvista/vis_pyvista/output/wrist_camera")
'''
ValueError: (array([[-0.310694  ,  0.421987  ,  0.851702  ],
       [-0.76672505, -0.64082857,  0.03835713],
       [ 0.56212541, -0.6412999 ,  0.52225405]]), array([ 0.06472467,  0.06806234, -0.0594516 ]))
'''