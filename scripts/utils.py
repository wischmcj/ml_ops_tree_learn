
import json
import os
from collections import defaultdict
import itertools
import open3d as o3d
from pandas.io.common import file_path_to_url
import scipy.spatial as sps
import numpy as np
import laspy

from numpy import array as arr
from numpy import asarray as array

from open3d.io import read_point_cloud, write_point_cloud as save

from TreeLearn.tree_learn.util import (munch_to_dict, get_root_logger, get_config)

from eval import file_to_o3d, read_in_steps_las, set_config_dirs, get_root_logger, get_attrs, color_coords_by_preds


from string import Template 
from glob import glob


def read_detail_results():
    # reading detail results
    input_file_dir = INPUT_FILE_DIR
    detail_file_dir = NON_TREE_D_TILES
    # '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/tree_details/detail_tiles'


    num = '12'
    to_read = glob(f'{detail_file_dir}/{num}*.npz')
    finished_trees =[]
    for f in to_read:
        # Find all results files for this tree
        tree_num = os.path.basename(f).split('_')[0]
        if tree_num in finished_trees:
            print(f'{tree_num} already finished')
            continue
        all_tree_files = glob(f'{detail_file_dir}/{tree_num}_detail_result_[0-9].npz')
        
        # combine data from all results files
        all_tree_data = []
        for f in all_tree_files:
            data = np.load(f)
            print(f'{f} has {len(data['points'])} points')
            all_tree_data.append(np.hstack([data['points'], data['colors'], data['intensity'][:,np.newaxis]]))
        full_tree = np.vstack(all_tree_data)
        full_tree_pcd= color_coords_by_preds(full_tree[:, :3], colors = full_tree[:, 3:6], return_pcd=True)
        
        # get data for source file. translate to align with detail data
        input_file = [f for f in glob(f'{input_file_dir}{tree_num}.las')][0]
        src_pcd = file_to_o3d(input_file, draw=True)  
        src_pcd.points = o3d.utility.Vector3dVector(np.array(src_pcd.points) + TRANSLATE)

        o3d.visualization.draw_geometries([full_tree_pcd, src_pcd])
        breakpoint()
        finished_trees.append(tree_num)
    
    input_file = [f for f in glob(f'{input_file_dir}{num}*.las')][0]
    
      
    


    # pcds = [file_to_o3d(f) for f in to_read]
    # all_pcd = join_pcds(pcds, config)



def split_to_grid(path, save_path= '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/non_tree_tiles/'):

    file_name = os.path.basename(path).split('.')[0]
    if path.endswith('.npz'):
        # mmap_array = np.memmap(path, dtype='int64', mode='r')
        data = np.load(path)
        all_pts = data['points']
        # Read in chunks
        chunk_size = 300000
        for i in range(0, len(all_pts), chunk_size):
            chunk = all_pts[i:i + chunk_size]

            save(save_path + f'{file_name}_{i/chunk_size}.npz', points=chunk)
            # Process the chunk
            print(f"Processing chunk from index {i} to {i + len(chunk) - 1}")
            # Example processing: print sum of chunk elements
            print(f"Chunk sum: {np.sum(chunk)}")
    else:
        src_data = np.load(path)

        with laspy.open(path) as f:
            # maxs = f.header.maxs
            # xmax = maxs[0]src_data = np.load(config.forest_path)
            # ymax = maxs[1]
            # # max = array([389.143, 246.158,  36.383])
            # # min =  array([268.363, 125.395, -24.534])
            # mins = f.header.mins
            # xmin = mins[0]
            # ymin = mins[1]
            # x = np.linspace(xmin, xmax, 10)
            # y = np.linspace(ymin, ymax, 10)
            # xv, yv = np.meshgrid(x, y)


            # print(f'{f.header.point_count=} points in file, file is too large. reading in every {reduction_factor}th row')
            # new_path = config.forest_path.replace('.las', f'_reduced_{reduction_factor}.{save_fmt}').replace('.laz', f'_reduced_{reduction_factor}.{save_fmt}')    
            for i, points in enumerate(f.chunk_iterator(10_000_000)):
                chunk_data = get_attrs(points, header=f.header, terrain_or_veg_only=False, get_intensity = True) 
                # pts_to_search = o3d.utility.Vector3dVector(chunk_data[:, :3])
                pts = chunk_data[:, :3]
                color = chunk_data[:, 3:6]/65280
                intensity = chunk_data[:, 6]

                file_path = os.path.dirname(save_path) + f'{file_name}_{i}.npz'
                save(file_path, points=pts, colors=color, intensity=intensity)
    

def cluster(pcd):
    nb_labels = np.array(pcd.cluster_dbscan(eps=2, min_points=500, print_progress=True))
    new_pcd = color_coords_by_preds(pcd.points, cvar= nb_labels, return_pcd=True)
    ret = o3d.visualization.draw_geometries_with_editing([new_pcd])
    # zoom_region = np.array([[min(pcd.points[:,0]), min(pcd.points[:,1])], [max(pcd.points[:,0]), max(pcd.points[:,1])]])
    breakpoint()
    # final_pts = zoom_pcd(zoom_region, pcd)
    # return final_pts, zoom_region
    return np.array(new_pcd.points)

def zoom(zoom_region, #=[(x_min,y_min), (x_max,y_max)],
        pts,
        colors = None,
        reverse=False):

    low_bnd = arr(zoom_region)[0,:]
    up_bnd =arr(zoom_region)[1,:]
    if isinstance(pts, list): pts = arr(pts)
    if len(up_bnd)==2:
        up_bnd = np.append(up_bnd, max(pts[:,2]))
        low_bnd = np.append(low_bnd, min(pts[:,2]))

    inidx = np.all(np.logical_and(low_bnd <= pts, pts <= up_bnd), axis=1)   
    # print(f'{max(pts)},{min(pts)}')
    in_pts = pts[inidx]
    in_colors= None
    if colors is not None : in_colors = colors[inidx]   
    
    if reverse:
        out_pts = pts[np.logical_not(inidx)]
        in_pts = out_pts
        if colors is not None: in_colors = colors[np.logical_not(inidx)]

    return in_pts, in_colors

def create_mesh(pcd):
    print('estimating normals')
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=.3, max_nn=10))
    pcd.orient_normals_consistent_tangent_plane(100)
    print('creating mesh')
    rec_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, o3d.utility.DoubleVector([0.2,0.5,0.7,.9,1,1.2,1.5,1.7,2]))
    rec_mesh.compute_vertex_normals()
    o3d.visualization.draw_geometries([rec_mesh])
    # tmesh = meshfix(rec_mesh,algo= 'repair')
    # mesh = tmesh.to_legacy()
    print('getting surface clusters')
    mesh_0,out_mesh, triangle_clusters = get_surface_clusters(rec_mesh,top_n_clusters=None)
    return mesh_0,out_mesh, triangle_clusters

def get_surface_clusters(mesh,
                       top_n_clusters=10,
                       min_cluster_area=None,
                       max_cluster_area=None): 
    """
        Identifies the connected components of a mesh,
            clusters them by proximity and filters for
            component groups matching the specified criteria.
    """
    # mesh = define_conn_comps(mesh,max_num_comps=10)
    # cluster index per triangle, 
    #   number of triangles per cluster, 
    #   surface area per cluster
    (triangle_clusters, cluster_n_triangles, cluster_area ) =  (mesh.cluster_connected_triangles())
    print(f'{cluster_n_triangles=}')
    print(f'{cluster_area}')
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    cluster_area = np.asarray(cluster_area)
    import copy
    mesh_0 = copy.deepcopy(mesh)
    out_mesh = copy.deepcopy(mesh)
    if top_n_clusters:
        largest_inds = np.argpartition(cluster_n_triangles, -top_n_clusters)[-top_n_clusters:]
        largest_ns = cluster_n_triangles[largest_inds]
        triangles_to_remove = cluster_n_triangles[triangle_clusters] < min(largest_ns)
        mesh_0.connected_(triangles_to_remove)
        # out_mesh.remove_triangles_by_mask(~triangles_to_remove)
    if max_cluster_area:
        triangles_to_remove = cluster_area[triangle_clusters] < max_cluster_area
        mesh_0.remove_triangles_by_mask(triangles_to_remove)
        out_mesh.remove_triangles_by_mask(~triangles_to_remove)
    if min_cluster_area:
        cluster_area[triangle_clusters] > min_cluster_area
        mesh_0.remove_triangles_by_mask(triangles_to_remove)
        out_mesh.remove_triangles_by_mask(~triangles_to_remove)
    return mesh_0,out_mesh, triangle_clusters

