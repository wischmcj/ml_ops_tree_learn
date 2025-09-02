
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



configs = {
    'tree_details_wrrr': {
        'TARGET': 'tree_details',
        'DETAIL_TILES_DIR': '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_recover/tiles/',
        'INPUT_FILE_DIR': '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr/pipeline/results/individual_trees/completely_inside/',
        'TRANSLATE': np.array([324.39993697, 184.67823092,  -6.11510738]) - np.array([-2.84,-.95,-6.21]),
        'CHUNK_SIZE': 1000000
    },
    'wrrr_small_as_detail': {
        'TARGET': 'wrrr_small',
        'DETAIL_TILES_DIR': '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/',
        'INPUT_FILE_DIR': '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/results/individual_trees/',
        'TRANSLATE': np.array([0,0,0]),
        'CHUNK_SIZE': 1000000
    },
    'wrrr_small_as_input': {
        'TARGET': 'wrrr_small',
        'DETAIL_TILES_DIR': '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/orig_detail/',
        'INPUT_FILE_DIR': '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/non_tree_tiles/',
        'TRANSLATE': np.array([324.39993697, 184.67823092,  -6.11510738]) -np.array([-2.84,-.95,-6.21]),
        'CHUNK_SIZE': 300000
    },
}

dirconfig = configs['wrrr_small_as_input']
# TARGET = 'tree_details'
TARGET = dirconfig['TARGET']

BASE_DIR = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/'
NON_TREE_V_PTS = BASE_DIR + TARGET + '/vicinity_pts/'
NON_TREE_D_TILES = BASE_DIR + TARGET + '/detail_tiles/'
NON_TREE_O_DETAIL = BASE_DIR + TARGET + '/orig_detail/'

# DETAIL_TILES_DIR = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_recover/tiles/'
DETAIL_TILES_DIR = dirconfig['DETAIL_TILES_DIR']

# input_file_dir = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr/pipeline/results/individual_trees/completely_inside/*'
INPUT_FILE_DIR = dirconfig['INPUT_FILE_DIR']

TRANSLATE = dirconfig['TRANSLATE']
CHUNK_SIZE = dirconfig['CHUNK_SIZE']

# This seems to be too much translation? Im seeing 104 being too high, 
# requiring subreaction of [-2.84,-1,-6.11510].... actually -np.array([-2.84,-.95,-6.21]) is better 
        # # max = array( [389.143, 246.158,  36.383])
        # # min =  array([268.363, 125.395, -24.534])

detail_bounds = {   'pipelineWoodRockyRiver1_20': [array([327.68 , 180.224,  -6.143]), array([335.87 , 188.415,   0.   ])],
                    'pipelineWoodRockyRiver1_33': [array([319.488, 180.224,   0.   ]), array([327.679, 184.319,   4.095])],
                    'pipelineWoodRockyRiver1_0': [array([313.591, 158.368, -24.534]), array([327.679, 180.223,   0.   ])],
                    'pipelineWoodRockyRiver1_1': [array([303.056, 176.128, -14.144]), array([327.679, 192.951,   0.   ])],
                    'pipelineWoodRockyRiver1_10': [array([319.488, 190.464,  -3.867]), array([327.679, 196.607,   0.   ])],
                    'pipelineWoodRockyRiver1_11': [array([319.488, 132.072, -16.631]), array([386.836, 196.607,   0.   ])],
                    'pipelineWoodRockyRiver1_12': [array([327.68 , 172.032,  -5.544]), array([335.871, 180.223,  -4.096])],
                    'pipelineWoodRockyRiver1_13': [array([329.728, 176.128,  -6.308]), array([335.871, 180.223,  -4.141])],
                    'pipelineWoodRockyRiver1_14': [array([327.68 , 172.032,  -5.896]), array([335.871, 180.223,   0.   ])],
                    'pipelineWoodRockyRiver1_15': [array([331.776, 172.032,  -7.345]), array([344.063, 180.223,   0.   ])],
                    'pipelineWoodRockyRiver1_16': [array([327.68 , 163.84 , -13.913]), array([360.447, 196.607,   0.   ])],
                    'pipelineWoodRockyRiver1_17': [array([327.68 , 180.224,  -6.686]), array([335.871, 184.319,  -4.096])],
                    'pipelineWoodRockyRiver1_18': [array([327.68 , 180.229,  -6.542]), array([335.871, 188.415,  -4.096])],
                    'pipelineWoodRockyRiver1_19': [array([327.68 , 184.32 ,  -7.431]), array([335.871, 188.415,  -4.096])],
                    'pipelineWoodRockyRiver1_2': [array([315.783, 180.224,  -5.843]), array([327.679, 188.415,   0.   ])],
                    'pipelineWoodRockyRiver1_21': [array([327.68 , 180.224,  -8.191]), array([344.063, 188.415,   0.   ])],
                    'pipelineWoodRockyRiver1_22': [array([327.68 , 180.224,  -6.393]), array([344.063, 192.511,   0.   ])],
                    'pipelineWoodRockyRiver1_23': [array([327.68 , 188.416,  -6.143]), array([331.775, 192.511,  -4.096])],
                    'pipelineWoodRockyRiver1_24': [array([329.728, 188.416,  -7.558]), array([335.871, 192.511,  -4.096])],
                    'pipelineWoodRockyRiver1_25': [array([327.68 , 188.416,  -8.191]), array([335.871, 196.607,  -2.048])],
                    'pipelineWoodRockyRiver1_26': [array([327.68 , 188.416,  -4.095]), array([335.871, 192.511,   0.   ])],
                    'pipelineWoodRockyRiver1_27': [array([306.613, 163.84 , -21.232]), array([389.143, 212.99 ,   0.   ])],
                    'pipelineWoodRockyRiver1_28': [array([270.928, 125.395, -21.499]), array([387.659, 246.158,  26.393])],
                    'pipelineWoodRockyRiver1_29': [array([294.912, 163.84 ,   0.   ]), array([327.679, 180.223,  16.383])],
                    'pipelineWoodRockyRiver1_3': [array([319.488, 180.224,  -5.63 ]), array([327.679, 188.415,   0.   ])],
                    'pipelineWoodRockyRiver1_30': [array([311.296, 163.84 ,   0.   ]), array([327.679, 180.223,  16.383])],
                    'pipelineWoodRockyRiver1_31': [array([294.912, 176.128,   0.   ]), array([327.679, 196.607,  16.383])],
                    'pipelineWoodRockyRiver1_32': [array([311.296, 180.224,   0.   ]), array([323.583, 188.415,   8.191])],
                    'pipelineWoodRockyRiver1_34': [array([319.488, 181.291,   0.   ]), array([327.679, 188.415,   6.143])],
                    'pipelineWoodRockyRiver1_35': [array([311.296, 180.224,   0.   ]), array([327.679, 196.607,   8.191])],
                    'pipelineWoodRockyRiver1_36': [array([311.297, 188.416,   0.   ]), array([327.679, 196.607,   8.191])],
                    'pipelineWoodRockyRiver1_37': [array([311.296, 180.224,   0.   ]), array([327.679, 196.607,  12.287])],
                    'pipelineWoodRockyRiver1_38': [array([311.296, 180.224,   8.192]), array([327.679, 196.607,  16.383])],
                    'pipelineWoodRockyRiver1_39': [array([294.912, 131.079,   0.   ]), array([360.447, 196.607,  28.679])],
                    'pipelineWoodRockyRiver1_4': [array([319.488, 180.224,  -4.095]), array([327.679, 184.319,   0.   ])],
                    'pipelineWoodRockyRiver1_40': [array([327.68 , 133.642,   0.   ]), array([380.706, 180.223,  24.856])],
                    'pipelineWoodRockyRiver1_41': [array([327.68, 163.84,   0.  ]), array([360.447, 188.415,  16.383])],
                    'pipelineWoodRockyRiver1_42': [array([327.68 , 180.224,   0.   ]), array([344.063, 196.607,   8.191])],
                    'pipelineWoodRockyRiver1_43': [array([327.68 , 180.224,   0.   ]), array([352.255, 196.607,  16.383])],
                    'pipelineWoodRockyRiver1_44': [array([268.363, 163.84 ,   0.   ]), array([387.343, 229.065,  32.514])],
                    'pipelineWoodRockyRiver1_45': [array([286.574, 196.608,   0.   ]), array([360.447, 242.279,  36.383])],
                    'pipelineWoodRockyRiver1_46': [array([327.68 , 196.608,   0.   ]), array([384.572, 240.484,  29.478])],
                    'pipelineWoodRockyRiver1_5': [array([319.488, 180.224,  -4.095]), array([327.679, 188.415,   0.   ])],
                    'pipelineWoodRockyRiver1_6': [array([314.353, 184.32 ,  -4.095]), array([327.679, 192.511,   0.   ])],
                    'pipelineWoodRockyRiver1_7': [array([313.604, 188.416,  -8.142]), array([327.679, 196.607,   0.   ])],
                    'pipelineWoodRockyRiver1_8': [array([319.488, 188.416,  -4.095]), array([325.631, 192.511,   0.   ])],
                    'pipelineWoodRockyRiver1_9': [array([323.584, 188.416,  -4.095]), array([327.679, 192.511,   0.   ])]}


import pickle 
from eval import load_data_custom, join_pcds, color_coords_by_preds

def save(*args, **kwargs):
    try:
        np.savez_compressed(*args, **kwargs)
    except Exception as e:
        print(f'error saving {e}')


def get_nbrs_and_save(query_pcd,bnd_box,v_pts,v_colors,file_name, v_intensity=[], result_num=0, draw_result=True):
    print(f'{len(v_pts)} points in vicinity found for {file_name}. Getting result number {result_num}')
    # save vicinity pts

    try:
        whole_tree = sps.KDTree(v_pts)
        print('Finding neighbors in vicinity') 
        dists,nbrs = whole_tree.query(np.array(query_pcd.points), k=200, eps=.05, workers=4) 

        nbrs = [x for x in set(itertools.chain.from_iterable(nbrs)) if x!= len(v_pts)]
        print(f'{len(nbrs)} nbrs found')
        od_pts       = np.asarray(v_pts)[nbrs]
        od_color     = np.asarray(v_colors)[nbrs]
        ## IDK Why but red and green seem switched in the original data
        od_color = np.array([od_color[:,1],od_color[:,0],od_color[:,2]]).T
        if len(v_intensity)>0:
            od_intensity = np.asarray(v_intensity)[nbrs]
        else:
            od_intensity = None

        file_path = NON_TREE_D_TILES + f'{file_name}_detail_result_{result_num}.npz'
        save(file_path,  points=od_pts, colors=od_color, intensity=od_intensity)

        # if draw_result:
        #     d_pcd = o3d.geometry.PointCloud()
        #     d_pcd.points = o3d.utility.Vector3dVector(od_pts)
        #     d_pcd.colors = o3d.utility.Vector3dVector(od_color)
        #     o3d.visualization.draw_geometries([d_pcd])

        #     q_pcd = o3d.geometry.PointCloud()
        #     q_pcd.points = o3d.utility.Vector3dVector(query_pcd.points)#-np.array([-2.84,-1,-6.11510]))
        #     q_pcd.colors = o3d.utility.Vector3dVector(np.array([[1,0,0]]*len(query_pcd.points)))

        #     v_pcd = o3d.geometry.PointCloud()
        #     v_pcd.points = o3d.utility.Vector3dVector(v_pts)
        #     o3d.visualization.draw_geometries([q_pcd, v_pcd])
        #     q_pcd.colors = o3d.utility.Vector3dVector(od_color)
        #     breakpoint()
            
    except Exception as e:
        print(f'error saving pcd for {file_name}:  {e} error saving pcd ')
    return nbrs

def recover_original_detail(pcd,
                            input_file,
                            draw_result = True,
                            save_fmt = None):
    """
        Reversing the initial voxelization (which was done to increase algo speed)
        Functions by (for each cluster) limiting parent pcd to just points withing the
            vicinity of the search cluster then performs a KNN search 
            to find neighobrs of points in the cluster
    """
    file_name = os.path.basename(input_file).split('.')[0]

    bnd_box = pcd.get_oriented_bounding_box()
    # print(f'recovering original detail for {input_file}')
    # pcd_bounds = [bnd_box.get_min_bound(),bnd_box.get_max_bound()]
    
    result_num = 0
    vicinity_pt_id_lists = defaultdict(list)
    
    v_pts = []
    v_colors = []
    v_intensity = []
    detail_tiles = glob(f'{DETAIL_TILES_DIR}*.npz')
    # detail_bounds = defaultdict(list)

    od_pts = np.array(pcd.points)
    od_color = np.array(pcd.colors)
    d_pcd = o3d.geometry.PointCloud()
    d_pcd.points = o3d.utility.Vector3dVector(od_pts)
    d_pcd.colors = o3d.utility.Vector3dVector(od_color)
    bnd_box.color = [1,0,0]
    o3d.visualization.draw_geometries([d_pcd, bnd_box])
    test,test_idxs = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=.95)  
    test_bnd_box = test.get_oriented_bounding_box()
    test_bnd_box.color = [1,0,0]
    o3d.visualization.draw_geometries([test, test_bnd_box])

    bnd_box = test_bnd_box
    breakpoint()
    # new_pt_ids = od_pts[od_pts[:, 2]>5]
    # new_pcd=pcd.select_by_index(new_pt_ids)
    
    # bnd_box.extent = (64.757, 42.6113, 21.4074)
    # bnd_box.center= (305.523, 184.873, 9.68425)

    # pcd=test
    # bnd_box = test_bnd_box
    # bnd_box.color = [1,0,0]
    
    od_pts = np.array(pcd.points)
    od_color = np.array(pcd.colors)

    # loop over original file and gather all points in the vicinity of the tile pcd
    for detail_file in detail_tiles:
        
        detail_file_name = os.path.basename(detail_file).split('.')[0]
        # Getting points from all files thatv_intensity could possibly contain the detail needed
        detail_data = np.load(detail_file)
        detail_pts = detail_data['points']

       
        # # o3d.visualization.draw_geometries([d_pcd])

        # d_pcd.colors = o3d.utility.Vector3dVector(np.array([[1,0,0]]*len(od_pts)))
        # # o3d.visualization.draw_geometries([d_pcd])
        # v_pcd = o3d.geometry.PointCloud()
        # v_pcd.points = o3d.utility.Vector3dVector(detail_pts)
        # o3d.visualization.draw_geometries([d_pcd, v_pcd])

        # if os.path.exists(f'{NON_TREE_V_PTS}{file_name}_vpt_ids.pkl'):
        #     with open(f'{NON_TREE_V_PTS}{file_name}_vpt_ids.pkl', 'Rb') as f:
        #         vicinity_pt_id_lists = pickle.load(f)

        if len(detail_pts)>0:
            all_pts_vect = o3d.utility.Vector3dVector(detail_pts)
            vicinity_pt_ids = bnd_box.get_point_indices_within_bounding_box(all_pts_vect) 
        
            if len(vicinity_pt_ids)>0:

                v_pt_values = detail_pts[vicinity_pt_ids]
                try:
                    v_pt_colors = detail_data['colors'][vicinity_pt_ids]
                except Exception as e:
                    v_pt_colors = np.array([[1,0,0]]*len(v_pt_values))
                try:
                    v_pt_intensity = detail_data['intensity'][vicinity_pt_ids]
                except Exception as e:
                    v_pt_intensity = []

                if len(v_pts)+len(v_pt_values)>12000000:
                    # v_colors = np.array([[1,0,0]]*len(v_pts))
                    nbrs = get_nbrs_and_save( pcd, bnd_box, v_pts, v_colors, file_name, v_intensity = v_intensity, result_num=result_num, draw_result=draw_result)
                    vicinity_pt_id_lists[f'nbr_orig_vpt_ids_{result_num}'] = np.array(vicinity_pt_id_lists[f'orig_vpt_ids_{result_num}'])[nbrs]
                    result_num+=1
                    v_pts = []
                    v_colors = []
                    v_intensity = []

                print(f'adding {len(vicinity_pt_ids)} out of {len(detail_pts)}')
                v_pts.extend(v_pt_values)
                v_colors.extend(v_pt_colors)
                v_intensity.extend(v_pt_intensity)
                # if not pre_calc_vic_pts:

                file_number = detail_file_name.split('_')[-1]
                # vicinity_pt_id_lists[detail_file_name] = vicinity_pt_ids
                orig_vpt_ids = [x+int(file_number)*CHUNK_SIZE for x in vicinity_pt_ids]
                vicinity_pt_id_lists[f'orig_vpt_ids_{result_num}'].extend(orig_vpt_ids)

        print(f'{len(v_pts)} points in vicinity from {detail_file_name}')
        if len(v_pts)>9000000:
            # v_colors = np.array([[1,0,0]]*len(v_pts))
            nbrs = get_nbrs_and_save( pcd, bnd_box, v_pts, v_colors, file_name, v_intensity = v_intensity, result_num=result_num, draw_result=draw_result)
            vicinity_pt_id_lists[f'nbr_orig_vpt_ids_{result_num}'] = np.array(vicinity_pt_id_lists[f'orig_vpt_ids_{result_num}'])[nbrs]
            result_num+=1
            v_pts = []     
     
     
            v_colors = []
            v_intensity = []
            # vicinity_pt_id_lists[detail_file_name] = []


    if len(v_pts)==0:
        print(f'no points in vicinity found for {input_file}')
    else:
        nbrs = get_nbrs_and_save( pcd,bnd_box, v_pts, v_colors, v_intensity, file_name, result_num, draw_result)
        vicinity_pt_id_lists[f'nbr_orig_vpt_ids_{result_num}'] = np.array(vicinity_pt_id_lists[f'orig_vpt_ids_{result_num}'])[nbrs]
        del pcd
        del v_colors
        del v_intensity
    
        with open(f'{NON_TREE_V_PTS}{file_name}_vpt_ids.pkl', 'wb') as f:
            pickle.dump(vicinity_pt_id_lists, f)

def read_and_recover( draw_result = True, save_result = True):
    files = glob(f'{INPUT_FILE_DIR}/*.npz')
    
    
    # to_read = glob(f'{NON_TREE_D_TILES}*.npz')
    # finished_trees =[]
    # for f in to_read:
    #     # Find all results files for this tree
    #     tree_num = os.path.basename(f).split('_')[0]
    #     finished_trees.append(tree_num)
    finished_trees = ['wrrr_non_tree_only_2', 'wrrr_non_tree_only_1','wrrr_non_tree_only_3']

    for input_file in files:
        # try:
        if any([x in input_file for x in finished_trees]):
            continue
        data = load_data_custom(input_file)
        if 'points' in data.files:
            data = data['points']
        else:
            data = data

        pts=data[:,:3]
        del data
        pts = pts + TRANSLATE
        # max_pts = 1000000
        max_pts = 1200000
        if len(pts)<1000 or len(pts)>max_pts: # should be 269/333
            print(f'skipping {os.path.basename(input_file)} with {len(pts)} points')
            continue
        print(f'starting with {len(pts)} points in {os.path.basename(input_file)}')

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        # final_pts = cluster(pcd)

        recover_original_detail(pcd, input_file, draw_result, save_result)
        # except Exception as e:
        #     print(f'error recovering original detail: {e}')
        # tile_meta_data[tile_file]['bnd_box'] = bnd_box
        # tile_meta_data[input_file]['orig_idxs'] = orig_idxs
        # tile_meta_data[input_file]['zoom_region'] = zoom_region

    # with open(BASE_DIR + TARGET + '/tile_meta_data.json', 'w') as json_file: 
    #     json.dump(tile_meta_data, json_file)    
    
    # split_to_grid(config)

def orig_detail_tiles():
    # work_item = 'wrrr_recover'
    work_item = 'wrrr_small'
    # creating tiles 
    data_dir = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/'
    results_dir = data_dir + f'{work_item}/pipeline/'
    config_path = f"{results_dir}/tree_learner_config.yaml"
    config = get_config(config_path)
    # Starting dirs
    config = set_config_dirs(config, results_dir)
    config.forest_path = '/media/penguaman/code/lidar/WoodRockyRiver1.las'
    logger = get_root_logger(os.path.join(results_dir, 'log_pipeline.txt'))

    pcds = read_and_recover(config)
    
def read_detail_results(prefix):
    # reading detail results
    input_file_dir = INPUT_FILE_DIR
    detail_file_dir = NON_TREE_D_TILES
    # '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/tree_details/detail_tiles'

    to_read = glob(f'{detail_file_dir}/{prefix}*.npz')
    to_read = ['wrrr_non_tree_only_0.npz',
                'wrrr_non_tree_only_1.npz',
                'wrrr_non_tree_only_2.npz',
                'wrrr_non_tree_only_3.npz',
            ]
    finished_trees =[]
    src_trees = []
    full_trees = []
    for f in to_read:
        # Find all results files for this tree
        file_name = os.path.basename(f).split('.')[0]
        if file_name in finished_trees:
            print(f'{file_name} already finished')
            continue

        all_tree_files = glob(f'{detail_file_dir}/{file_name}_detail_result_[0-9].npz')
        all_tree_files.extend(glob(f'{detail_file_dir}/{file_name}_detail_result_[0-9][0-9].npz'))
        
        # combine data from all results files
        all_tree_data = []
        total_num_pts = 0
        for f in all_tree_files:
            data = np.load(f)
            num_pts = len(data['points'])
            total_num_pts+=num_pts
            print(f'{f} has {len(data['points'])} points')
            all_tree_data.append(np.hstack([data['points'], data['colors'], data['intensity'][:,np.newaxis]]))
        print(f'{file_name} has {total_num_pts} points')
        full_tree = np.vstack(all_tree_data)
        full_tree_pcd= color_coords_by_preds(full_tree[:, :3], colors = full_tree[:, 3:6], return_pcd=True)
        # np.savez_compressed('/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/orig_detail/wrrr_non_tree_only_0_orig_detail.npz',points = full_tree[:,:3], colors = full_tree[:, 3:6], intensity =full_tree[:,6])

        src_data = np.load(f'/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/non_tree_tiles/{file_name}.npz')
        src_pts = src_data['points']
        src_tree_pcd= color_coords_by_preds(src_pts[:, :3],colors = np.array([[1,0,0]]*len(src_pts)), return_pcd=True)
        # get data for source file. translate to align with detail data
        # input_file = [f for f in glob(f'{input_file_dir}{file_name}.las')][0]
        # src_pcd = file_to_o3d(input_file, draw=True)  
        # src_pcd.points = o3d.utility.Vector3dVector(np.array(src_pcd.points) + TRANSLATE)

        o3d.visualization.draw_geometries([full_tree_pcd])
        o3d.visualization.draw_geometries([src_tree_pcd])
        src_trees.append(src_tree_pcd)
        full_trees.append(full_tree_pcd)
        finished_trees.append(file_name)
    breakpoint()
    # input_file = [f for f in glob(f'{input_file_dir}{prefix}*.las')][0]
    
    

if __name__ == "__main__":
    # split_to_grid('/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/wrrr_non_tree_only.npz')

    # orig_detail_tiles()
    read_detail_results(prefix = 'wrrr_non_tree_only')


    # import laspy
    # from glob import glob
    # data_dir = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr/pipeline/results/individual_trees/completely_inside/'
    # test = glob(data_dir+'*')
    # [laspy.open(las_file).header.point_count for las_file in test]



# def get_ids_in_use(config, draw_result = True, save_result = True):
#     id_file_keys = []
#     for detail_file in detail_tiles:
#         detail_file_name = os.path.basename(detail_file).split('.')[0]
#         id_file_keys.append(detail_file_name)
        

#     master_vid_file = defaultdict(list)

#     file_dir = input_file_dir
#     files = glob(f'{file_dir}') 
#     detail_tiles = glob(f'{DETAIL_TILES_DIR}*')
#     id_files = []
#     file_vids = []
#     orig_vids = []
#     for input_file in files:
#         file_name = os.path.basename(input_file).split('.')[0]
        
#         file_path = f'{NON_TREE_V_PTS}{file_name}_vpt_ids.pkl'
#         if os.path.exists(file_path):
#             id_files.append(file_path)
        

#         v_id_dict = None
#         try:
#             with open(file_path, 'rb') as f:
#                 v_id_dict = pickle.load(f)
#         except Exception as e:
#             print(f'error loading {file_path}: {e}')
        
#         if v_id_dict is not None:
#             for k in v_id_dict.keys():
#                 if 'nbr_orig_vpt_ids_' in k:
#                     orig_vids.extend(v_id_dict[k])
        