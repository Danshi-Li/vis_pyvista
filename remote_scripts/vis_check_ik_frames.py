import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
import trimesh as tm
import numpy as np
import torch
import json
from tqdm import tqdm
import random
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from vis_pyvista.utils import quaternion_to_matrix
from vis_pyvista.vis_save import Vis
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *
from gx_utils.dtype import *
from gx_utils.robot.robot_model.pin_model import PinRobotModel
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
robot = PinRobotModel(urdf_G1)

vis = Vis()
all_vis = []
qpos = [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0] + \
                [0.2, 0.3, 0.0, 1.28, 0, 0, 0] + \
                [0]*12 + \
                [0.2, -0.3, 0.0, 1.28, 0.0, 0.0, 0.0] + \
                [0] * 8 + \
                [1.3, 0.1, 0, 0]
qpos=np.array(qpos)
eef_pose = robot.fk_link(qpos, link='R_hand_base_link')
shoulder_pose = robot.fk_link(qpos, link='right_shoulder_pitch_link')
delta_trans = shoulder_pose[0] - eef_pose[0]
print(delta_trans, np.linalg.norm(delta_trans))
all_vis.append(vis.robot(urdf_G1,qpos=qpos,mesh_type='visual'))
vis.save(all_vis,f"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/check_home_pose")