import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath('.'))
import numpy as np
from tqdm import tqdm
import random
import glob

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
from gx_utils.dtype import *
from vis_pyvista.vis_save import Vis
from vis_pyvista.pin_model import PinRobotModel
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *

QPOS_PERMUTE = [
    0,1,2,
    61,62,
    3,4,5,6,7,8,9,

    15,16,17,18,
    19,20,21,22,
    27,28,29,30,31,
    23,24,25,26,
    10,11,12,13,14,

    32,33,34,35,36,37,38,
    44,45,46,47,
    48,49,50,51,
    56,57,58,59,60,
    52,53,54,55,
    39,40,41,42,43,
]
QPOS_PERMUTE = [0,1] + [n+2 for n in QPOS_PERMUTE]


urdf = f"{GX_STORAGE_PATH}/asset/robot/galbot_one_golf/galbot_one_golf_sharpa.urdf"
data_paths = glob.glob(f'/mnt/project/niangao/lidanshi/Workspace/galbot_vla/src/sim_data_gen/storage/retarget_niangao_for_training/v2/**/**.npz')
data_path = random.choice(data_paths)
print(data_path)
traj_full = np.load(data_path,allow_pickle=True)
robot = PinRobotModel(urdf)
vis = Vis()
all_vis = []

seq_keys = ['dof_pos', 'root_pos', 'root_rot']
traj = dict()

for seq_key in traj_full.keys():
    traj[seq_key] = traj_full[seq_key]
    # if seq_key in seq_keys:
    #     traj[seq_key] = traj_full[seq_key][:traj_full['keyframe']]
    # else:
    #      traj[seq_key] = traj_full[seq_key]
colors = ['pink', 'blue', 'green']
for i in tqdm(range(len( traj['dof_pos']))):
    # color = colors[int(i>int(traj['keyframe'][0])) + int(i>int(traj['keyframe'][1]))]
    color=None
    frame_vis = []
    qpos = traj['dof_pos'][i,QPOS_PERMUTE]
    trans = traj['root_pos'][i]
    rot = quat2rot(traj['root_rot'][i])
    vis_G1 = vis.robot(urdf,qpos=qpos,trans=trans,rot=rot,mesh_type='visual', opacity=1.0,unpack=False,color=color)
    frame_vis += vis_G1
    all_vis.append(frame_vis)

vis.save(all_vis,"/mnt/home/lidanshi/Visualization/output/vis_retarget")