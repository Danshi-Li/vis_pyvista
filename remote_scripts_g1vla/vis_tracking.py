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
from scipy.spatial.transform import Rotation as R
from vis_pyvista.utils import quaternion_to_matrix
from vis_pyvista.vis_save import Vis
from gx_utils.file_manager import GX_STORAGE_PATH
from gx_utils.transform import *
from gx_utils.dtype import *
from gx_utils.robot.robot_model.pin_model import PinRobotModel
urdf_G1 = f"{GX_STORAGE_PATH}/asset/robot/G1/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"  #g1_29dof.urdf"
robot = PinRobotModel(urdf_G1)

def get_mesh(path: Path):
    mesh = tm.load(path, force='mesh')
    mesh.remove_degenerate_faces()
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    mesh.vertices = np.stack([(x, -z, y) for (x,y,z) in mesh.vertices.view(np.ndarray)]) # to world pos
    return mesh

def yaw_diff(self, q1: np.ndarray, q2: np.ndarray, initial_yaw=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算两个四元数之间的偏航角差"""
    R1 = R.from_quat(q1, scalar_first=False).as_matrix()
    R2 = R.from_quat(q2, scalar_first=False).as_matrix()

    yaw1 = np.arctan2(R1[1, 0], R1[0, 0])
    yaw2 = np.arctan2(R2[1, 0], R2[0, 0])

    diff = yaw1 + initial_yaw - yaw2
    normalized_diff = np.arctan2(np.sin(diff), np.cos(diff))
    return normalized_diff, yaw1, yaw2

gt_path = '/DATA/disk0/GalbotVLA/galbot_mj/storage/data/mocap/loco_grasp_dev/v8_mm_command_2_scene_00593e46-062e-4bdd-8ee9-1043387c40f4_modified@000005@example18766-0to798.npz'
gt_traj = np.load(gt_path,allow_pickle=True)['qpos']
rollout_path = '/DATA/disk0/GalbotVLA/galbot_mj/storage/rollout/easier_traj-v8_mm_command_2_scene_00593e46-062e-4bdd-8ee9-1043387c40f4_modified@000005@example18766-0to798.npz.npy'
rollout_info = np.load(rollout_path,allow_pickle=True)[None][0]
rollout_traj = rollout_info['qpos']
interact_rollout_path = '/DATA/disk0/GalbotVLA/galbot_mj/storage/rollout/interact_easier_traj-v8_mm_command_2_scene_00593e46-062e-4bdd-8ee9-1043387c40f4_modified@000005@example18766-0to798.npz.npy'
interact_rollout_info = np.load(interact_rollout_path,allow_pickle=True)[None][0]
interact_rollout_traj = interact_rollout_info['qpos']
original_data = np.load('/DATA/disk0/GalbotVLA/motion_matching/storage/data/loco_grasp_v8/v8_mm_command_2_scene_00593e46-062e-4bdd-8ee9-1043387c40f4_modified@000005@example18766.npz',allow_pickle=True)


traj_flags = original_data['traj_flags']
original_traj = original_data['traj_robot_matched']
assert len(gt_traj) == len(rollout_traj)

scene_name = '00593e46-062e-4bdd-8ee9-1043387c40f4_modified'
room_dir = f"/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/3dfront/rooms/{scene_name}"
with open(f'{room_dir}/manifest.json', 'r') as f:
    room_cfg = json.load(f)

stage_color_dict = {
    0: 'red',
    1: 'orange',
    2: 'yellow',
    3: 'green',
    4: 'cyan',
    5: 'blue',
}

scene_obj_dict = original_data['scene_obj_dict'][None][0]
for v in scene_obj_dict.values():
    if v.name == 'supporting_surface':
        table_path = v.path
interact_table_meta_fname = '/DATA/disk0/GalbotVLA/galbot_vla/src/sim_data_gen/storage/3dfront/rollout_table_params/dev.npy'
table_meta = np.load(interact_table_meta_fname, allow_pickle=True)[None][0]
metric = dict()

vis = Vis()
all_vis = []
vec_metrics = []
for i in tqdm(range(len(gt_traj))):
    frame_vis = []

    for obj_dict in room_cfg:
        mesh_path = f'{room_dir}/mesh/{obj_dict["obj"]}'
        if mesh_path.split('/')[-1] == table_path.split('/')[-1]:
            table_pieces = glob.glob(mesh_path.replace('.obj','ConvexHulls/*.obj'))
            for piece in table_pieces:
                vis_obstacle = vis.mesh(path=piece,color='red',rot=table_meta['table_pose'][:3,:3], trans=table_meta['table_pose'][:3,3], opacity=1.0, scale=table_meta["table_scale"])
                frame_vis += vis_obstacle

    qpos_gt = np.concatenate([
        gt_traj[i,7:7+22],
        original_traj[np.clip(i-15,0,len(traj_flags)-1),7+22:7+34],
        gt_traj[i,7+22:7+29],
        original_traj[np.clip(i-15,0,len(traj_flags)-1),7+41:7+53],
    ])
    _qpos_rollout = np.concatenate([
        rollout_traj[i,7:7+22],
        original_traj[np.clip(i-15,0,len(traj_flags)-1),7+22:7+34],
        rollout_traj[i,7+22:7+29],
        original_traj[np.clip(i-15,0,len(traj_flags)-1),7+41:7+53],
    ])
    _interact_qpos_rollout = np.concatenate([
        interact_rollout_traj[i,7:7+22],
        original_traj[np.clip(i-15,0,len(traj_flags)-1),7+22:7+34],
        interact_rollout_traj[i,7+22:7+29],
        original_traj[np.clip(i-15,0,len(traj_flags)-1),7+41:7+53],
    ])
    qpos_rollout = rollout_traj[i,7:-7]
    interact_qpos_rollout = interact_rollout_traj[i,7:-7]
    qpos_rollout = np.concatenate([
        qpos_rollout[:22],
        qpos_rollout[26:28],
        qpos_rollout[28:30],
        qpos_rollout[32:34],
        qpos_rollout[30:32],
        qpos_rollout[22:26],
        qpos_rollout[34:41],
        qpos_rollout[45:47],
        qpos_rollout[47:49],
        qpos_rollout[51:53],
        qpos_rollout[49:51],
        qpos_rollout[41:45],
    ])
    interact_qpos_rollout = np.concatenate([
        interact_qpos_rollout[:22],
        interact_qpos_rollout[26:28],
        interact_qpos_rollout[28:30],
        interact_qpos_rollout[32:34],
        interact_qpos_rollout[30:32],
        interact_qpos_rollout[22:26],
        interact_qpos_rollout[34:41],
        interact_qpos_rollout[45:47],
        interact_qpos_rollout[47:49],
        interact_qpos_rollout[51:53],
        interact_qpos_rollout[49:51],
        interact_qpos_rollout[41:45],
    ])
    # pose_target = rollout_traj[i,-7:]
    pose_target = interact_rollout_traj[547,-7:]
    target_T = pose_target[:3] 
    target_R = quat2rot(pose_target[3:7])
    R_gt = quat2rot(gt_traj[i,3:7])
    R_rollout = quat2rot(rollout_traj[i,3:7])
    T_gt = gt_traj[i,:3]
    T_rollout = rollout_traj[i,:3]

    interact_T_rollout = interact_rollout_traj[i,:3]
    interact_R_rollout = quat2rot(interact_rollout_traj[i,3:7])
    vis_gt = vis.robot(urdf_G1,qpos=qpos_gt,mesh_type='visual', opacity=1.0,trans=T_gt, rot=R_gt, color=stage_color_dict[traj_flags[np.clip(i-15,0,len(traj_flags)-1)]])
    vis_rollout = vis.robot(urdf_G1,qpos=qpos_rollout,mesh_type='visual', opacity=0.5,trans=T_rollout, rot=R_rollout, color='pink')
    vis_interact_rollout = vis.robot(urdf_G1,qpos=interact_qpos_rollout,mesh_type='visual', opacity=0.5,trans=interact_T_rollout, rot=interact_R_rollout, color='green')
    vis_mesh = vis.mesh(path='/DATA/disk0/Workspace/Dexonomy-private/assets/object/ycb_bench/077_rubiks_cube/mesh/simplified.obj',scale=np.array([0.07,0.07,0.07]),trans=target_T,rot=target_R, color='cyan')
    # frame_vis += vis_gt
    frame_vis += vis_interact_rollout
    frame_vis += vis_rollout
    frame_vis += vis_mesh

    # debug ik frames
    vis_ik_curr = vis.pose(trans=interact_rollout_info['debug_ik_curr'][i,:3,3], rot=interact_rollout_info['debug_ik_curr'][i,:3,:3])
    vis_ik_target = vis.pose(trans=interact_rollout_info['debug_ik_target'][i,:3,3], rot=interact_rollout_info['debug_ik_target'][i,:3,:3])
    frame_vis += vis_ik_curr
    frame_vis += vis_ik_target
    all_vis.append(frame_vis)

    # record metrics
    # profile entire traj, calculate at begin-to-reach-down frame
    xy_displacement = np.linalg.norm(T_rollout-T_gt)
    yaw_displacement, _, _ = yaw_diff(gt_traj[i,3:7], rollout_traj[i,3:7], rollout_traj[0,3:7])
    
    wrist_T_gt_rf, wrist_R_gt_rf = robot.fk_link(qpos_gt, link='R_hand_base_link')
    wrist_T_rollout_rf, wrist_R_rollout_rf = robot.fk_link(qpos_rollout, link='R_hand_base_link')
    wrist_R_gt_wf = np.einsum('ab,bc->ac', R_gt, wrist_R_gt_rf)
    wrist_T_gt_wf = np.einsum('ab,b->a', R_gt, wrist_T_gt_rf) + T_gt
    wrist_R_rollout_wf = np.einsum('ab,bc->ac', R_rollout, wrist_R_rollout_rf)
    wrist_T_rollout_wf = np.einsum('ab,b->a', R_rollout, wrist_T_rollout_rf) + T_rollout
    # profile entire traj, calculate at begin-to-squeeze frame
    wrist_position_diff_rf = np.linalg.norm(wrist_T_rollout_rf - wrist_T_gt_rf)
    wrist_position_diff_wf = np.linalg.norm(wrist_T_rollout_wf - wrist_T_gt_wf)
    wrist_ori_diff_rf = R.from_matrix(np.einsum('ab,bc->ac', wrist_R_gt_rf.T, wrist_R_rollout_rf)).magnitude()
    wrist_ori_diff_wf = R.from_matrix(np.einsum('ab,bc->ac', wrist_R_gt_wf.T, wrist_R_rollout_wf)).magnitude()
    # TODO: reach-down and lift-up straightness: calculate through reach-down
    if i>0 and traj_flags[np.clip(i-15+20,0,len(traj_flags)-1)] == 3 and traj_flags[np.clip(i-15+19,0,len(traj_flags)-1)] == 2:
        pre_down_wrist_wf = wrist_T_rollout_wf
    if i>0 and traj_flags[np.clip(i-15+1,0,len(traj_flags)-1)] == 3 and traj_flags[np.clip(i-15,0,len(traj_flags)-1)] == 2:
        post_down_wrist_wf = wrist_T_rollout_wf

    step_metrics = [xy_displacement, yaw_displacement, wrist_position_diff_rf, wrist_position_diff_wf, wrist_ori_diff_rf, wrist_ori_diff_wf]
    vec_metrics.append(step_metrics)

try:
    reach_down_dir_cos = ((pre_down_wrist_wf - post_down_wrist_wf) / np.linalg.norm(pre_down_wrist_wf - post_down_wrist_wf))[2]
except:
    reach_down_dir_cos = [None]

# TODO: fill metric dict
metric['xy_displacement'] = np.array([v[0] for v in vec_metrics])
metric['yaw_displacement'] = np.array([v[1] for v in vec_metrics])
metric['wrist_position_diff_rf'] = np.array([v[2] for v in vec_metrics])
metric['wrist_position_diff_wf'] = np.array([v[3] for v in vec_metrics])
metric['wrist_ori_diff_rf'] = np.array([v[4] for v in vec_metrics])
metric['wrist_ori_diff_wf'] = np.array([v[5] for v in vec_metrics])
metric['reach_down_dir_cos'] = [reach_down_dir_cos] * len(vec_metrics)
key_frame = (traj_flags<3).sum()
for k in metric.keys():
    print(k, metric[k][key_frame])
metric_save_path = f'/DATA/disk0/GalbotVLA/galbot_mj/storage/rollout_metric/{rollout_path.split("/")[-1].split(".")[0]}.json'
os.makedirs(os.path.dirname(metric_save_path), exist_ok=True)
with open(metric_save_path, 'w') as f:
    json.dump({k:metric[k][key_frame] for k in metric.keys()}, f)

vis.save(all_vis,"/DATA/disk0/Visualization/vis_pyvista/vis_pyvista/output/vis_tracking")