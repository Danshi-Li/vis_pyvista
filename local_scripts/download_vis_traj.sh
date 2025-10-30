cd /home/lidanshi/Desktop/Workspace/vis_pyvista
VIS_NAME=example_traj
IP=103.237.29.242 PORT=65535 REMOTE_USER=lidanshi KEY=/home/lidanshi/.ssh/id_rsa REMOTE_PATH=/mnt/afs/DexGraspData/Temp_Visualization/outputs/${VIS_NAME} LOCAL_PATH=./tmp/${VIS_NAME} python vis_pyvista/vis_pyvista.py