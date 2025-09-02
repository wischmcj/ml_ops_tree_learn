import numpy as np
import open3d as o3d
import pprint
import pickle
import os
import os.path as osp
import logging
import laspy
# from open3d.io import read_point_cloud as read_pcd
from tree_learn.util.data_preparation import INSTANCE_LABEL_IGNORE_IN_RAW_DATA, voxelize, compute_features, load_data, SampleGenerator
import shutil
from munch import Munch

N_JOBS = 10 # number of threads/processes to use for several functions that have multiprocessing/multithreading enabled




# get hash values of voxelized points
def get_hash_values(voxelized_points):
    hash_values = []
    for point in voxelized_points:
        point_tuple = tuple(point)
        hash_value = hash(point_tuple)
        hash_values.append(hash_value)
    return hash_values

# get for each hash value the original indices (indices of the original point cloud that each voxelized point corresponds to)
def get_hash_mapping(hash_values, original_idx):
    hash_mapping = {}
    for i, hash_value in enumerate(hash_values):
        hash_mapping[hash_value] = original_idx[i]
    return hash_mapping


# function to generate tiles
def generate_tiles(cfg, forest_path, logger, return_type='original',data = None):
    plot_name = os.path.basename(forest_path)[:-4]
    base_dir = os.path.dirname(os.path.dirname(forest_path))

    # dirs for data saving
    voxelized_dir = osp.join(base_dir, f'forest_voxelized{cfg.voxel_size}')
    features_dir = osp.join(base_dir, 'features')
    save_dir = osp.join(base_dir, 'tiles')
    os.makedirs(voxelized_dir, exist_ok=True)
    os.makedirs(features_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    # voxelize forest and optionally calculate hash mapping to original points
    ## File ops
    # logger.info('voxelizing forest...')
    # save_path_voxelized = osp.join(voxelized_dir, f'{plot_name}.npz')
    # save_path_voxelized_original_idx = osp.join(voxelized_dir, f'{plot_name}_original_idx.pkl')
    # save_path_hash_mapping = osp.join(voxelized_dir, f'{plot_name}_hash_mapping.pkl')
    # breakpoint()
    # if (not osp.exists(save_path_voxelized)) or (return_type == 'original' and not osp.exists(save_path_voxelized_original_idx)):
    #     ## read in data + voxelize
    #     if data is None:
    #         data = load_data(forest_path)
    #     # data = np.load(forest_path)['points']
    #     data, original_idx = voxelize(data, cfg.voxel_size)
    #     data = data.astype(np.float32)
    #     data = np.round(data, 2)
    #     np.savez_compressed(save_path_voxelized, points=data[:, :3], labels=data[:, 3])

    #     if return_type == 'original':
    #         original_idx = [list(item) for item in original_idx]
    #         # hash mapping to serialize and save
    #         hash_values = get_hash_values(data[:, :3])
    #         hash_mapping = get_hash_mapping(hash_values, original_idx)
    #         with open(save_path_voxelized_original_idx, 'wb') as f:
    #             pickle.dump(original_idx, f)
    #         with open(save_path_hash_mapping, 'wb') as f:
    #             pickle.dump(hash_mapping, f)
    #         del hash_values, original_idx, hash_mapping
            
    # # calculating features
    # logger.info('calculating features...')
    # save_path_features = osp.join(features_dir, f'{plot_name}_new.npz')
    # if not osp.exists(save_path_features):
    #     # data = load_data(save_path_voxelized)
    #     data = np.load(save_path_voxelized)['points']
    #     data = np.hstack([data, INSTANCE_LABEL_IGNORE_IN_RAW_DATA * np.ones(len(data))[:,np.newaxis]])
    #     features = compute_features(points=data.astype(np.float64), search_radius=cfg.search_radius_features, feature_names=['verticality'], num_threads=N_JOBS)
    #     np.savez_compressed(save_path_features, features=features)
        
    # add cfg args that were generated dynamically based on plot
    logger.info('getting tiles...')
    cfg.sample_generator.plot_path = osp.join(voxelized_dir, f'{plot_name}.npz')
    cfg.sample_generator.features_path = osp.join(features_dir, f'{plot_name}.npz')
    cfg.sample_generator.save_dir = save_dir

    # generate tiles
    obj = SampleGenerator(**cfg.sample_generator)
    obj.tile_generate_and_save(cfg.inner_edge, cfg.outer_edge, cfg.stride, logger=logger)
    breakpoint()
    try:
        obj.save()
    except Exception as e:
        breakpoint()
        print(e)
    return obj


def get_root_logger(log_file=None, log_level=logging.INFO):
    logger = logging.getLogger('TreeLearn')
    # if the logger has been initialized, just return it
    if logger.hasHandlers():
        return logger

    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=log_level)
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, 'w')
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)

    return logger

def munch_to_dict(obj):
    if isinstance(obj, Munch):
        return {key: munch_to_dict(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [munch_to_dict(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(munch_to_dict(item) for item in obj)
    else:
        return obj

import open3d as o3d
def read_in_steps(config):
    with laspy.open(config.forest_path) as f:
        i=0
        tot = 0
        for chunk in f.chunk_iterator(100_000_000):
            # if step:
            #     breakpoint()
            # if i>0:
            coords = np.vstack((chunk.x, chunk.y, chunk.z)).transpose()
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(coords)
            # pcd = pcd.voxel_down_sample(.05)
            np.savez_compressed(f'{config.forest_path_voxelized[:-4]}_{i}.npz', points=np.asarray(pcd.points))
            tot+=len(coords)
            i+=1
        print(tot)
    # for i in range(rng[0],rng[1]):
    #     file= f'{path[:-4]}_{i}.npz'
    #     try:
    #         coords = np.load(file)
    #     except:
    #         print(f'{file} not found')
    #         pass
    #     if i>0:
    #         data = np.concatenate([data,coords.get('points')],axis=0)
    #     else:
    #         data =coords.get('points')
    # breakpoint()
    # xyz = data[:, :3].astype(np.float64)
    # xyz_mean = np.mean(xyz, 0).astype(np.float64)
    # xyz_centered = xyz - xyz_mean
    return 


def prep_config_tiles(config, config_path=None):
    
    # quick and dirty fix for the fact that method throws errors/does not work with high-magnitude coords
    # --> center coords and de-center at the end
    # data = load_data(config.forest_path)
    # breakpoint()

    
    # data = load_data
    # step = True

    # breakpoint()
    # data = np.asarray([[]])
    data = np.asarray(data.points)
    # avoids overwriting of original file
    path = os.path.dirname(config.forest_path)
    if not config.forest_path.endswith('.npz'):
        config.forest_path = path[:-4] + f'.npz'
    else:
        config.forest_path = path[:-4] + f'.npy'
    step = 0
    path = config.forest_path
    from glob import glob
    files = glob('*',root_dir=f'{config.base_dir}/forests')
    for file in files:
        fpath = f'{config.base_dir}/forests/{file}'
        breakpoint()
        keys= [x for x in data.keys()]
        data = np.load(fpath)['points']
        # if 'colors' in keys:
        #     data = np.hstack([data, data['colors']])
        # if 'labels' in keys:
        #     data = np.hstack([data, data['labels']])
        # else:
        data = np.hstack([data, INSTANCE_LABEL_IGNORE_IN_RAW_DATA * np.ones(len(data))[:,np.newaxis]])
        # np.savez_compressed(config.forest_path, points=xyz_centered)
        # breakpoint()
        logger = get_root_logger(os.path.join(config.documentation_dir, 'log_pipeline.txt'))
        logger.info(pprint.pformat(munch_to_dict(config), indent=2))
        if config_path is not None:
            shutil.copy(config_path, os.path.join(config.documentation_dir, os.path.basename(config_path)))

        # generate tiles used for inference and specify path to it in dataset config
        config.dataset_test.data_root = os.path.join(config.tiles_dir, 'npz')
        obj = generate_tiles(config.sample_generation, config.forest_path, logger, config.save_cfg.return_type, data)
        step+=1
    return obj

def laspy_to_o3d(color_by_file = True):
    base_dir = '/media/penguaman/5e27cc6f-292a-4199-b844-50e1ebbe21d7/results/epip/pipeline/results/individual_trees/completely_inside/'
    files = glob(f'*.las',root_dir=f'{base_dir}')
    points = []
    pcds = []
    from matplotlib import pyplot as plt

    if color_by_file:
        len_files = len(files)
        colors = plt.get_cmap('plasma')((np.arange(len_files) / len_files))
        colors = colors[:, :3]
    else:
        colors = []
    for i, file in enumerate(files):
        pts = laspy.read(f'{base_dir}/{file}')
        pts = np.vstack((pts.x, pts.y, pts.z)).transpose()
        if color_by_file:
            file_colors = np.vstack((pts.red, pts.green, pts.blue)).transpose()
            colors = np.vstack((colors, file_colors))
        # points.extend(pts)
        # test = np.load('data/wrrr/collective/pipeline/forest/WoodRockyRiver1.npz')
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector([colors[i]]*len(pts))
        pcds.append(pcd)
    o3d.visualization.draw_geometries(pcds)

if __name__ == "__main__":
    # import sys

    # data_root = 'data/wrrr'
    # data_dir = f'{data_root}/collective/pipeline'
    # tldir = f''
    # sys.path.append(f"tools/pipeline")
    # print(sys.path)
    # import pprint
    # from tree_learn.util import get_config

    # config_path = f"../TreeLearn/configs/pipeline/pipeline.yaml"
    # config = get_config(config_path)

    # # adjust config
    # config.forest_path = f"{data_dir}/forest/WoodRockyRiver1.npz"
    # # config.forest_path = '/media/penguaman/5e27cc6f-292a-4199-b844-50e1ebbe21d7/WoodRockyRiver1.las'
    # config.dataset_test.data_root = f"{data_dir}/tiles"
    # config.tile_generation = True
    # config.pretrain = f"{data_root}/model_weights.pth"
    # config.sample_generation.stride = 0.9 # small overlap of tiles
    # config.shape_cfg.outer_remove = False # default value = 13.5
    # config.save_cfg.save_treewise = True
    # config.save_cfg.return_type = "voxelized_and_filtered"
    # config.save_cfg.save_formats = ['.las']

    # test = np.load('data/wrrr/collective/pipeline/forest/WoodRockyRiver1.npz')
    # read_in_steps('data/wrrr/collective/pipeline/forest/WoodRockyRiver1.npz')

    # print(pprint.pformat(config.toDict(), indent=2))
    # obj = prep_config_tiles(config,config_path)
    # breakpoint()
    # print('done')

    # import open3d as o3d
    # orig_file = 'WoodRockyRiver1'
    # # test = np.load('data/wrrr/collective/pipeline/forest_voxelized0.1/WoodRockyRiver1.npz')
    from glob import glob
    # base_dir = os.path.dirname(os.path.dirname(config.forest_path))
    

    # xyz = np.asarray(points)
    # xyz_mean = np.mean(xyz, 0).astype(np.float64)
    # xyz_centered = xyz - xyz_mean
    # np.savez_compressed(config.forest_path, points=xyz_centered)
    
    breakpoint()



    