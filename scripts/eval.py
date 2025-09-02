from collections import defaultdict
import glob
import os
import numpy as np
import argparse
import pickle
import pprint
import shutil

import laspy
import pandas as pd
import open3d as o3d
import matplotlib.pyplot as plt



# ## Setting working dir to allow calling local TreeLearn code

# print("Initial CWD:", os.getcwd())
# cwd_dir = os.path.basename(os.getcwd())
# if cwd_dir == 'scripts':
#     os.chdir('..')
# elif cwd_dir != 'ml_ops_tree_learn':
#     print('**** WARNING: Not in ml_ops_tree_learn directory ****')

# import sys
# test =  os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) + '/TreeLearn'
# sys.path.insert(0, test)

# A local copy of tree learn is used here to
#   allow for customizations
from TreeLearn.tree_learn.util import (munch_to_dict, get_root_logger,
                             get_coords_within_shape, get_hull_buffer, get_hull, get_cluster_means,
                             propagate_preds, save_treewise, load_data, save_data, 
                             get_config, propagate_preds_hash_full, propagate_preds_hash_vox)
from numpy import array as arr
from generate_tiles import prep_config_tiles, generate_tiles
from TreeLearn.tree_learn.util.data_preparation import SampleGenerator


TREE_CLASS_IN_PYTORCH_DATASET = 0
NON_TREES_LABEL_IN_GROUPING = 0
NOT_ASSIGNED_LABEL_IN_GROUPING = -1
START_NUM_PREDS = 1

INSTANCE_LABEL_IGNORE_IN_RAW_DATA = -1 # label for unlabeled in raw data
NON_TREE_CLASS_IN_RAW_DATA = 0 # label for non-trees in raw data

# config_by_src_file = {
#     'wrrr': {
#         # Output has 6053609 points, run through pipeline to get labels and such 
#         # has individual tree data saved, doesnt seem to have color data or intensity
#         'forest_path': '/media/penguaman/data1/ml_ops_data_dir/WRRR/pipeline/forest/WoodRockyRiver1_source.las',
#         'results_dir': '/media/penguaman/data1/ml_ops_data_dir/WRRR/pipeline/results',
#         'pw_results_file': '/media/penguaman/data1/ml_ops_data_dir/wrrr/pipeline/results/pointwise_results/pointwise_results.npz',
#         'documentation_dir': '/media/penguaman/data1/ml_ops_data_dir/WRRR/pipeline/documentation',
#         'base_dir': '/media/penguaman/data1/ml_ops_data_dir/WRRR/pipeline',
#         'voxelized_data_dir': '/media/penguaman/data1/ml_ops_data_dir/WRRR/pipeline/forest_voxelized0.05',
#     }
#     'wrrr_reduced_4_filtered': {
#         # This is a reduced version of the pw results file, taking every 4th point
#         # Colors represent trees not orig colors
#         'forest_path': '/media/penguaman/data1/ml_ops_data_dir/WRRR/pipeline/forest/WoodRockyRiver1_reduced_4_filtered.npz',
#     }
#     'wrrr_source': {
#         # Original file, 460504222 points
#         # This is the file that is the most complete for source data (has color and intensity)
#         'forest_path': '/media/penguaman/code/lidarWoodRockyRiver1.las',
#     }

#     'wrrr_small': {
#         # All non-terrain points left uncategorized by orig run
#         # preserves orig colors
# }


def join_pcds(pcds, config):
    pts = [arr(pcd.points) for pcd in pcds]
    colors = [arr(pcd.colors) for pcd in pcds]
    single_pcd = True
    labels = None 
    log=get_root_logger(os.path.join(config.documentation_dir, 'log_pipeline.txt'))
    log.info('creating pcds from points')
    pcds = []
    tree_pts= []
    tree_color=[]
    if not isinstance(pts[0],list) and not isinstance(pts[0],np.ndarray):
        pts = [pts]
    if not labels:
        labels = np.asarray([idx for idx,_ in enumerate(pts)])
    if (not colors):
        labels = arr(labels)
        max_label = labels.max()
        try:
            label_colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
        except Exception as e:
            log.info('err')

    # for pcd, color in zip(tree_pcds, colors): pcd.paint_uniform_color(color[:3])
    for pts, color in zip(pts, colors or label_colors): 
        if not colors: 
            # if true, then colors were generated from labels
            color = [color[:3]]*len(pts)
        if single_pcd:
            log.info(f'adding {len(pts)} points to final set')
            tree_pts.extend(pts)
            tree_color.extend(color)
        else:
            cols = [color[:3]]*len(pts)
            log.info(f'creating pcd with {len(pts)} points')
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            pcd.colors = o3d.utility.Vector3dVector(color)
            pcds.append(pcd)
    if single_pcd:
        log.info(f'combining {len(tree_pts)} points into final pcd')
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(tree_pts)
        pcd.colors = o3d.utility.Vector3dVector([x for x in tree_color])
        pcds.append(pcd)
    return pcds

def set_config_dirs(config, override_dir=None):

    base_dir = os.path.dirname(os.path.dirname(config.forest_path))
    config.base_dir = base_dir
    if override_dir:
        old_base_dir = base_dir
        base_dir = override_dir
    config.documentation_dir = os.path.join(base_dir, 'documentation')
    config.unvoxelized_data_dir = os.path.join(base_dir, 'forest')
    config.voxelized_data_dir = os.path.join(base_dir, f'forest_voxelized{config.sample_generation.voxel_size}')
    config.tiles_dir = os.path.join(base_dir, 'tiles')
    config.results_dir_name = getattr(config.save_cfg, 'results_dir', 'results')
    config.results_dir = os.path.join(base_dir, config.results_dir_name)
    config.indv_tree_dir = os.path.join(config.results_dir, 'individual_trees')
    config.pointwise_dir = os.path.join(os.path.join(config.results_dir, 'pointwise_results'), 'pointwise_results.npz')
    for key, value in config.items():
        if isinstance(value, str):
            config[key] = value.replace(old_base_dir, base_dir)
    return config

def config_processing(config, 
                           config_path=None):
    """
        This is just a copy of the pipeline run code after ensemble results
    """
    logger = get_root_logger(os.path.join(documentation_dir, 'log_pipeline.txt'))

    ### SETUP OF CONFIG VARIABLES ###
    plot_name = os.path.basename(config.forest_path)[:-4]
    config.plot_name = plot_name
    set_config_dirs(config)
    globals().update(config)

    base_dir = os.path.dirname(os.path.dirname(config.forest_path))
    documentation_dir = os.path.join(base_dir, 'documentation')
    unvoxelized_data_dir = os.path.join(base_dir, 'forest')
    voxelized_data_dir = os.path.join(base_dir, f'forest_voxelized{config.sample_generation.voxel_size}')
    tiles_dir = os.path.join(base_dir, 'tiles')
    results_dir_name = getattr(config.save_cfg, 'results_dir', 'results')
    results_dir = os.path.join(base_dir, results_dir_name)

    logger.info(pprint.pformat(munch_to_dict(config), indent=2))
    logger.info(f'base_dir: {base_dir}')

    to_log = [base_dir, results_dir_name, results_dir, documentation_dir, unvoxelized_data_dir, voxelized_data_dir, tiles_dir]
    logger.info('Final config dirs:', [f'{member}' for member in to_log])

    to_create = [documentation_dir, unvoxelized_data_dir, voxelized_data_dir, tiles_dir, results_dir]
    for dir in to_create: os.makedirs(dir, exist_ok=True)

    # # documentation
    if config_path is not None:
        shutil.copy(config_path, os.path.join(documentation_dir, os.path.basename(config_path)))
    
    # quick and dirty fix for the fact that method throws errors/does not work with high-magnitude coords
    # --> center coords and de-center at the end
    data = load_data(config.forest_path)

    # avoids overwriting of original file
    if not config.forest_path.endswith('.npz'):
        config.forest_path = config.forest_path[:-4] + '.npz'
    else:
        config.forest_path = config.forest_path[:-4] + '.npy'
    return config, data, (plot_name, base_dir, documentation_dir, unvoxelized_data_dir, voxelized_data_dir, tiles_dir, results_dir_name, results_dir)

def save_treewise_from_results(config, data):
    coords, offset_predictions, offset_labels, semantic_prediction_logits, semantic_labels, instance_labels, backbone_feats, input_feats, instance_preds, instance_preds_after_initial_clustering = data

    cluster_means = get_cluster_means(coords[instance_preds != NON_TREES_LABEL_IN_GROUPING] + offset_predictions[instance_preds != NON_TREES_LABEL_IN_GROUPING], 
                                      instance_preds[instance_preds != NON_TREES_LABEL_IN_GROUPING])
    hull = get_hull(coords[:, :2], config.shape_cfg.alpha)
    cluster_means_within_hull = get_coords_within_shape(cluster_means, hull)

    # get information whether trees have points very close to hull (used for saving trees in different categories later)
    hull_buffer_small = get_hull_buffer(coords[:, :2], config.shape_cfg.alpha, buffersize=config.shape_cfg.buffer_size_to_determine_edge_trees)
    mask_coords_at_edge = get_coords_within_shape(coords, hull_buffer_small)
    instance_preds_at_edge = np.unique(instance_preds[mask_coords_at_edge])
    instance_preds_at_edge = np.delete(instance_preds_at_edge, np.where(instance_preds_at_edge == NON_TREES_LABEL_IN_GROUPING))
    insts_not_at_edge = np.ones(len(cluster_means_within_hull))
    insts_not_at_edge[instance_preds_at_edge-1] = 0
    insts_not_at_edge = insts_not_at_edge.astype('bool')
    return insts_not_at_edge, cluster_means_within_hull

def process_results(config, results_file, 
                           config_path=None):
    
    logger = get_root_logger(os.path.join(documentation_dir, 'log_pipeline.txt'))
    logger.info(f'base_dir: {base_dir}')

    config, data, paths = config_processing(config=config,config_path=config_path)
    xyz = data[:, :3].astype(np.float64)
    xyz_mean = np.mean(xyz, 0).astype(np.float64)
    xyz_centered = xyz - xyz_mean

    plot_name, base_dir, documentation_dir, unvoxelized_data_dir, voxelized_data_dir, tiles_dir, results_dir_name, results_dir =paths    
    
    past_results = load_data(f'{results_file}')
    coords, offset_predictions, offset_labels, semantic_prediction_logits, semantic_labels, instance_labels, backbone_feats, input_feats, instance_preds, instance_preds_after_initial_clustering = past_results

    # get information whether tree clusters are within or outside hull (used for saving tree in different categories later)
    if config.save_cfg.save_treewise:
        insts_not_at_edge, cluster_means_within_hull = save_treewise_from_results(config, past_results)

    # propagate predictions to original forest
    if config.save_cfg.return_type == 'original':
        logger.info(f'{plot_name}: Propagating predictions to original points')
        coords_to_return = load_data(config.forest_path)[:, :3]
        hash_mapping_path = os.path.join(voxelized_data_dir, f'{plot_name}_hash_mapping.pkl')
        with open(hash_mapping_path, 'rb') as pickle_file:
            hash_mapping = pickle.load(pickle_file)
        preds_to_return, not_yet_propagated = propagate_preds_hash_full(coords, instance_preds, coords_to_return, hash_mapping)

    elif config.save_cfg.return_type == 'voxelized':
        logger.info(f'{plot_name}: Propagating predictions to voxelized points')
        voxelized_forest_path = os.path.join(voxelized_data_dir, f'{plot_name}.npz')
        coords_to_return = load_data(voxelized_forest_path)[:, :3]
        preds_to_return, not_yet_propagated = propagate_preds_hash_vox(coords, instance_preds, coords_to_return)

    elif config.save_cfg.return_type == 'voxelized_and_filtered': # 'voxelized_and_filtered' is identical to 'voxelized' if no point filtering is specified in configs/_modular/sample_generation.yaml
        coords_to_return = coords
        preds_to_return = instance_preds
        not_yet_propagated = np.zeros(len(coords_to_return), dtype=bool)

    # optionally remove outer points
    if config.shape_cfg.outer_remove:
        logger.info(f'{plot_name}: ##########ca########## prepare remove outer points ####################')
        hull_buffer_large = get_hull_buffer(coords[:, :2], config.shape_cfg.alpha, buffersize=config.shape_cfg.outer_remove)
        mask_coords_to_return_within_hull_buffer_large = get_coords_within_shape(coords_to_return, hull_buffer_large)
        masks_inner_coords_to_return = np.logical_not(mask_coords_to_return_within_hull_buffer_large)
        coords_to_return = coords_to_return[masks_inner_coords_to_return]
        preds_to_return = preds_to_return[masks_inner_coords_to_return]
        not_yet_propagated = not_yet_propagated[masks_inner_coords_to_return]
    # propagate predictions to points that were not yet propagated
    if not_yet_propagated.any():
        preds_to_return[not_yet_propagated] = propagate_preds(coords, instance_preds, coords_to_return[not_yet_propagated], n_neighbors=5)
        
    # # add xyz_mean again which was potentially subtracted at the beginning
    coords_to_return = coords_to_return.astype(np.float64) + xyz_mean
        
    # save
    logger.info(f'{plot_name}: #################### Saving ####################')
    full_dir = os.path.join(results_dir, 'full_forest')
    os.makedirs(full_dir, exist_ok=True)

    for save_format in config.save_cfg.save_formats:
        save_data(np.hstack([coords_to_return, preds_to_return.reshape(-1, 1)]), save_format, plot_name, full_dir)
    if config.save_cfg.save_treewise:
        trees_dir = os.path.join(results_dir, 'individual_trees')
        os.makedirs(trees_dir, exist_ok=True)
        save_treewise(coords_to_return, preds_to_return, cluster_means_within_hull, insts_not_at_edge, "las", trees_dir, NON_TREES_LABEL_IN_GROUPING)
    return

def color_continuous_map(pcd, cvar):
    if len(cvar)>0:
        density_colors = plt.get_cmap('plasma')((cvar - cvar.min()) / (cvar.max() - cvar.min()))
        density_colors = density_colors[:, :3]
        pcd.colors = o3d.utility.Vector3dVector(density_colors)
    print('warning, length 0 array')
    return pcd, density_colors

def draw_polygon(df):
    df.plot()
    plt.show()

def get_attrs(data, header=None, data_format='las', terrain_or_veg_only = True, get_intensity = False):
    print(f'converting las file to attrs')
    if data_format == 'npz' or data_format == 'pts':
        if header is None:
            header = {'coords': (0, 3), 'colors': (3, 6), 'labels': (6, 7)}
        points = data[:, header['coords'][0]:header['coords'][1]].T
        colors = data[:, header['colors'][0]:header['colors'][1]].T
        labels = data[:, header['labels'][0]:header['labels'][1]].T
        data = np.hstack([points,colors, labels])
        return data
    elif data_format == 'las':
        las_file = data
        if header is None:
            header = las_file.header
        x = las_file.X * header.scales[0] + header.offsets[0]
        y = las_file.Y * header.scales[1] + header.offsets[1]
        z = las_file.Z * header.scales[2] + header.offsets[2]
        red = las_file.red
        blue = las_file.blue
        green = las_file.green
        points = np.vstack((x, y, z)).T
        colors = np.vstack((red, blue, green)).T
        print(f'Basic attrs extracted from data')
        if get_intensity:
            intensity = np.array(las_file.intensity)
            colors = np.hstack([colors, intensity[:,np.newaxis]])

        if hasattr(las_file, 'treeID') and hasattr(las_file, 'classification'):
            print(f'Extracting treeID and classification')
            treeID = np.array(las_file.treeID)
            classes = np.array(las_file.classification)

            if terrain_or_veg_only:
                tree_mask = treeID != 0
                non_tree_mask = np.isin(classes, [1, 2]) # terrain or vegetation according to For-Instance labeling convention (https://zenodo.org/records/8287792)
                unlabeled_mask = np.logical_not(tree_mask) & np.logical_not(non_tree_mask)
                assert (tree_mask & non_tree_mask & unlabeled_mask).sum() == 0
                
                labels = np.ones(len(points))
                labels[tree_mask] = treeID[tree_mask]
                labels[non_tree_mask] = NON_TREE_CLASS_IN_RAW_DATA
                labels[unlabeled_mask] = INSTANCE_LABEL_IGNORE_IN_RAW_DATA
            else:
                labels = np.array(treeID, classes).T
            labels_by_row = labels[:,np.newaxis]

            data = np.hstack([points,colors, labels_by_row])
        
        else:
            data = np.hstack([points,colors])
    return data

def load_data_custom(path,
                    npz_attrs = None,
                    terrain_or_veg_only = True,
                    reduction_factor = 4):
    assert path.endswith('npy') or path.endswith('npz') or path.endswith('las') or path.endswith('laz') or path.endswith('txt')
    if path.endswith('npy'):
        data = np.load(path)
    elif path.endswith('npz'):
        data = np.load(path)
        if npz_attrs is not None:
            data = np.hstack([data[attr][:,np.newaxis] if len(data[attr].shape)==1 else data[attr] for attr in npz_attrs])
    elif path.endswith('.las') or path.endswith('.laz'):
        las_file = np.array([])
        print(f'Reading in {path}')
        with laspy.open(path) as f:
            if f.header.point_count> 100_000_000:
                all_data = []
                print(f'{f.header.point_count=} points in file, file is too large. reading in every {reduction_factor}th row')
                new_path = path.replace('.las', f'_reduced_{reduction_factor}_filtered.las').replace('.laz', f'_reduced_{reduction_factor}_filtered.laz')    
                for points in f.chunk_iterator(10_000_000):
                    points =points[::reduction_factor]
                    chunk_data = get_attrs(points, header=f.header, terrain_or_veg_only=terrain_or_veg_only)
                    all_data.append(chunk_data)
                data = np.vstack(all_data)
                new_pcd = laspy.create(point_format=f.header.point_format)
                new_pcd.x = data[:, 0]
                new_pcd.y = data[:, 1]
                new_pcd.z = data[:, 2]
                new_pcd.red = data[:, 3]
                new_pcd.blue = data[:, 4]
                new_pcd.green = data[:, 5]
                new_pcd.write(new_path)
                path = new_path
                las_file = laspy.read(path)
            else:
                las_file = laspy.read(path)
                data = get_attrs(las_file)
                
        print(f'Extracting attrs from data from {path}')
        
        
    elif path.endswith('txt'):
        data = pd.read_csv(path, delimiter=' ').to_numpy()
    
    # assert data.shape[1] == 6 or data.shape[1] == 7
    # if data.shape[1] == 3:
    #     data = np.hstack([data, INSTANCE_LABEL_IGNORE_IN_RAW_DATA * np.ones(len(data))[:,np.newaxis]])
    return data

def to_o3d(coords=None, colors=None, labels=None, las=None):
    if las is not None:
        las = np.asarray(las)
        coords = las[:, :3]
        if las.shape[1]>3:
            labels = las[:, 3]
        if las.shape[1]>4:
            colors = las[:, 4:7]       
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(coords)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors)/255)
    elif labels is not None:
        pcd, _ = color_continuous_map(pcd,labels)
    # labels = labels.astype(np.int32)
    return pcd

def process_indv_trees(metrics):

    # draw joined trees
    # for sub_dir, sub_dir_files in metrics['individual_trees'].items():
    #     pcds= [file_name_value['pcd'] for _, file_name_value in sub_dir_files.items()]
    #     joined = join_pcds(pcds, config)
    #     o3d.visualization.draw_geometries([joined])
    #     o3d.io.write_point_cloud(joined, f'/media/penguaman/code/code/ActualCode/ml_ops_tree_learn/remote_data/wrrr/pipeline/results/individual_trees/{sub_dir}.las')
    breakpoint()
    
    pcds = [[fname['pcd'] for _, fname in files.items()] 
                for sub_dir, files in metrics['individual_trees'].items()]
    join_list = [join_pcds(pcds, config) for pcds in pcds]
    for joined in join_list:
        o3d.visualization.draw_geometries(joined)
    
    # Get lengths of trees
    lengths = [[(file_name,len(file_name_value['pcd'].points)) for file_name, file_name_value in sub_dir_files.items()] for sub_dir, sub_dir_files in metrics['individual_trees'].items()]
    lengths = [item for sublist in lengths for item in sublist]
    lengths.sort(key=lambda x: x[1])
    import pickle
    with open('/media/penguaman/code/code/ActualCode/ml_ops_tree_learn/remote_data/wrrr/pipeline/results/individual_trees/lengths.pkl', 'wb') as f: pickle.dump(lengths, f)
    
def load_indv_trees(config,
                    requested_metrics,
                    read_in_filter = lambda data: len(data)>500000,
                    join_cutoff = lambda points: len(points)>300000000,
                    return_pcds = False):
    logger = get_root_logger(os.path.join(config.documentation_dir, 'log_pipeline.txt'))
    file_to_label = defaultdict(int)
    bounds = defaultdict(int)
    logger.info('starting indv trees')
    indv_tree_metrics=defaultdict(dict)

    # get all indv tree files
    all_files = glob.glob(os.path.join(config.indv_tree_dir,'*', '*.las'))
    # filter files to only subdirs requested
    sub_dirs = set([os.path.basename(os.path.dirname(file_path)) for file_path in all_files])
    req_sub_dirs = [sd for sd in sub_dirs 
                        if any([sd in metric for metric in requested_metrics]) or 'individual_trees' in requested_metrics]
    file_lists = [list(filter(lambda f: sub_dir in f ,all_files)) for sub_dir in req_sub_dirs]

    for files in file_lists:
        pcds = []
        points=[]
        all_points=[]
        read_files =0
        # read in file, determine if size>cutoff
        # if yes, aggregate and add to final pcd
        for idf, file_path in enumerate(files):
            file_name = os.path.basename(file_path)
            sub_dir = os.path.basename(os.path.dirname(file_path))
            new_data = load_data_custom(file_path)
            # Intended to only read in small or large trees
            if read_in_filter(new_data):
                logger.info(f'Using tree {file_name}')
                read_files+=1
                points.extend(new_data)
                new_data = np.asarray(new_data)
                new_labels = new_data[:, 3]
                file_to_label[file_name] = np.unique(new_labels)  
                bounds[file_name] = (np.min(new_data[:, :3],axis=0),np.max(new_data[:, :3],axis=0))
            # Intented to batch points into a list of pcds
            if len(points)>0 and ( idf==(len(files)-1) or join_cutoff(points)):
                logger.info(f'{len(points)} points found in {read_files} files')
                points =  np.asarray(points)
                coords = data[:, :3]
                labels = data[:, 3]
                colors = data[:, 4:7] 
                if return_pcds:
                    pcd = to_o3d(coords=coords, colors = colors, labels=labels)
                    pcds.append(pcd)
                else:
                    all_points.extend(points)
                points = []
        # After all files have been parsed
        if read_files>0:
            logger.info(f'{file_to_label=}')
            if return_pcds:
                o3d.visualization.draw_geometries(pcds)
                indv_tree_metrics[sub_dir]['pcds'] = pcds
            else:
                indv_tree_metrics[sub_dir]['points'] = all_points
            indv_tree_metrics[sub_dir]['file_to_label'] = file_to_label
            indv_tree_metrics[sub_dir]['bounds'] = bounds
            # for idp,pcd in enumerate(pcds):
            #     o3d.io.write_point_cloud(f'{config.indv_tree_dir}/gr_100M_lt_500M_joined_{sub_dir}.pcd',pcds[0])
    breakpoint()
    return indv_tree_metrics
    
def load_results(config
                 ,requested_metrics: list[str]
                 ,**kwargs):
    """
    Loads results from the pointwise results file.
    """
    logger = get_root_logger(os.path.join(config.documentation_dir, 'log_pipeline.txt'))
    logger.info(f'Loading results for {config.results_dir}')
    forest_name = os.path.basename(config.forest_path)[:-5]
    options = {
        'pw_preds': (config.pointwise_dir,None,None ), #['coords' ,'offset_predictions' ,'offset_labels' ,'semantic_prediction_logits' ,'semantic_labels' ,'instance_labels'  ,'backbone_feats' ,'input_feats' ,'instance_preds' ,'instance_preds_after_initial_clustering']),
        'original_forest': (os.path.dirname(config.forest_path),forest_name,['points','labels']),
        'voxelized_forest': (config.voxelized_data_dir,forest_name,None),
        'non_tree_points': (config.indv_tree_dir,'non_trees',['points','labels']),
        'tiles': (config.sample_generation, config.forest_path, logger, config.save_cfg.return_type)
        # 'voxelized_and_filtered': ['coords' ,'instance_preds'],
        # 'individual_trees': (config.results_dir,'individual_trees',['coords' ,'preds']),
    }  
    to_load = [(metric,*options[metric]) for metric in requested_metrics if metric in options]
    metrics = {}

    for metric,directory, file_name, attrs in to_load:
        logger.info(f'Loading {metric} from {directory}/{file_name}')
        if file_name is not None:
            qual_path =f'{os.path.join(directory, file_name)}.{config.save_cfg.save_formats[0]}'
        else:
            qual_path = directory
        data = load_data_custom(qual_path, attrs)
        metrics[metric] = data

    if any(['individual_trees' in metric for metric in requested_metrics]):
        metrics['individual_trees'] = load_indv_trees(config, requested_metrics,**kwargs)
    return metrics

def file_to_o3d(file_path,
                save = False,
                draw = False):
    file_path_no_ext = file_path.split('.')[0]
    file_name = os.path.basename(file_path)
    new_data = load_data_custom(file_path)
    # Intended to only read in small or large trees
    new_data = np.asarray(new_data)
    print(f'{file_name=} has shape {new_data.shape}')

    new_labels = new_data[:, 3]
    coords = new_data[:, :3]
    colors = new_data[:, 4:7] 
    labels = new_data[:, 3]
    print(f'Creating pcd for {file_name}')
    pcd = to_o3d(coords=coords, colors = colors, labels=labels)
    if save:
        print(f'Saving pcd for {file_name}')
        o3d.io.write_point_cloud(pcd, f'{file_path_no_ext}.pcd')
    if draw:
        print(f'Drawing pcd for {file_name}')
        o3d.visualization.draw_geometries([pcd])
    return pcd

def configure_and_load_results(data_dir = '/media/penguaman/data/ml_ops_data_dir/', 
                                target='wrrr',
                                requested_metrics = ['pw_preds'], 
                                config_file = 'tree_learner_config.yaml',
                                filters = {'height': { 'min': 0, 'max': 25}, 
                                            'points': { 'min': 10000000, 'max': None}}
                                ):
    from tree_learn.util import get_config
    
    if data_dir[-1] != '/':
        data_dir += '/'
    results_dir = data_dir + f'{target}/pipeline'
    config_path = f"{results_dir}/{config_file}"
    config = get_config(config_path)
    # Starting dirs 
    set_config_dirs(config, results_dir)
   
    # requested_metrics = ['original_forest','voxelized_forest','individual_trees']
    #### Filter options 
    # 25-50 w 100000000 points are all good
    # 25-50 w 10000000 points are all good
    min_height = filters['height']['min']
    max_height = filters['height']['max']
    def height_filter(data):
        ''' Returns true if the tree is between min_height and max_height'''
        meets_min = max(data,key=lambda x: x[2])[2] - min(data,key=lambda x: x[2])[2]>min_height
        meets_max = max(data,key=lambda x: x[2])[2] - min(data,key=lambda x: x[2])[2]<max_height
        return meets_min and meets_max

    min_points = filters['points']['min']
    # max_points = 100000000
    max_points = filters['points']['max']
    def points_filter(data):
        '''
        Returns true if the tree has more than 10000000 points
        '''
        meets_min = len(data)>min_points
        if max_points is not None:
            meets_max = len(data)<max_points
        else:
            meets_max = True
        return meets_min and meets_max

    ## Reading in individual trees
    # ['individual_trees.completely_inside','individual_trees.trunk_base_outside','individual_trees.trunk_base_inside']
    # requested_metrics = ['individual_trees.non_trees']
    # requested_metrics = ['tiles']
    metrics = load_results(config, requested_metrics,
                            # Determines what fies are read in 
                            read_in_filter = height_filter,
                            join_cutoff = points_filter,
                            return_pcds = False)
    to_return = dict.fromkeys(requested_metrics)
    breakpoint()
    if  'individual_trees' in requested_metrics:
        points = [sub_dir.get('points',[]) for sub_dir in metrics['individual_trees'].values()]
        for cat in points:    
            test = to_o3d(las=cat)
            o3d.visualization.draw_geometries([test])

    # breakpoint()
    # bounds = [list(sub_dir.get('file_to_o3dbounds',{}).values()) for sub_dir in metrics['individual_trees'].values()]
    # bounds = [item for sublist in bounds for item in sublist]
    # breakpoint()
    # heights = [b[1][2] - b[0][2] for b in bounds]
    # tall_idxs = np.where(np.asarray(heights)>10)[0]
    breakpoint()
    return metrics
    
def read_in_pointwise(config, results_dir):
    data=np.load(f'{results_dir}/results/pointwise_results/pointwise_results.npz')
    print(data.keys())
    coords  = data.get('coords')
    offset_predictions  = data.get('offset_predictions')
    offset_labels  = data.get('offset_labels')
    semantic_prediction_logits  = data.get('semantic_prediction_logits')
    semantic_labels  = data.get('semantic_labels')
    instance_labels  = data.get('instance_labels')
    backbone_feats  = data.get('backbone_feats')
    input_feats  = data.get('input_feats')
    instance_preds  = data.get('instance_preds')
    instance_preds_after_initial_clustering = data.get('instance_preds_after_initial_clustering')
    return data, coords, offset_predictions, offset_labels, semantic_prediction_logits, semantic_labels, instance_labels, backbone_feats, input_feats, instance_preds, instance_preds_after_initial_clustering

def color_coords_by_preds(coords, cvar=None,cvar_min=None,cvar_max=None, colors=None, return_pcd=False, downsample=None):
    import open3d as o3d
    from matplotlib import pyplot as plt
    pcd = o3d.geometry.PointCloud()
    if colors is not None:
        pcd.points = o3d.utility.Vector3dVector(coords)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        if downsample is not None:
            pcd = pcd.uniform_down_sample(downsample)
    else:
        if cvar is not None:
            if cvar_min is not None and cvar_max is not None:
                    pcd.points = o3d.utility.Vector3dVector(coords[(cvar<cvar_max) & (cvar>cvar_min)])
                    cvar = cvar[(cvar<cvar_max) & (cvar>cvar_min)]
            else:
                pcd.points = o3d.utility.Vector3dVector(coords)
                cvar = cvar

            density_colors = plt.get_cmap('plasma')((cvar - cvar.min()) / (cvar.max() - cvar.min()))
            density_colors = density_colors[:, :3]
            pcd.colors = o3d.utility.Vector3dVector(density_colors)

    # color_continuous_map(pcd, labels)
    o3d.visualization.draw_geometries([pcd])
    if return_pcd:
        return pcd

default_features = ['eigenvalue_sum', 'omnivariance', 'eigenentropy', 'anisotropy', 'planarity', 'linearity', 'PCA1', 'PCA2','surface_variation', 'sphericity', 'verticality','nx', 'ny', 'nz', 'number_of_neighbors', 'eigenvalue1', 'eigenvalue2', 'eigenvalue3', 'eigenvector1x', 'eigenvector1y', 'eigenvector1z','eigenvector2x', 'eigenvector2y', 'eigenvector2z', 'eigenvector3x', 'eigenvector3y', 'eigenvector3z']

def read_in_steps_las(config, 
                    reduction_factor = 2, 
                    save_fmt = 'npz',
                    terrain_or_veg_only = True):
    if config.forest_path.endswith('.pts'):
        chunksize = 10000000
        for chunk in pd.read_csv(config.forest_path, delimiter=' ',  chunksize=chunksize):
            points =chunk[::reduction_factor]
            try:
                chunk_data = get_attrs(points, data_format='pts', terrain_or_veg_only=terrain_or_veg_only)
            except:
                breakpoint()
            all_data.append(chunk_data)
        try:
            data = np.vstack(all_data)
        except:
            breakpoint()
            print(f'Error stacking data, saving as las')
    elif config.forest_path.endswith('.npz'):
        src_data = np.load(config.forest_path)
        # data = src_data['arr_0'][:,::reduction_factor]
        # data = src_data['arr_0']
        new_path = config.forest_path.replace('.las', f'_reduced_{reduction_factor}.{save_fmt}').replace('.laz', f'_reduced_{reduction_factor}.{save_fmt}')    
        data = np.hstack([src_data['points'], src_data['colors'], src_data['labels'][:,np.newaxis]])
        data = data[::reduction_factor]
        breakpoint()
        if save_fmt == 'npz':
               try:
                   np.savez_compressed(new_path, points=data[:, :3], colors=data[:, 3:6], labels=data[:, 6])
               except:
                   breakpoint()
                   print(f'Error saving data, saving as las')
        # chunksize = 10000000
        # for i in range(0, src_data.shape[0], chunksize):
        #     points = src_data.get('points')[i:i + chunksize]
        #     points = points[::reduction_factor]  
        #     try:
        #         chunk_data = get_attrs(points, data_format='npz', terrain_or_veg_only=terrain_or_veg_only)
        #     except:
        #         breakpoint()
        #     all_data.append(chunk_data)
        # try:
        #     data = np.vstack(all_data)
        # except:
        #     breakpoint()
        #     print(f'Error stacking data, saving as las')
    else:
        with laspy.open(config.forest_path) as f:
            all_data = []
            print(f'{f.header.point_count=} points in file, file is too large. reading in every {reduction_factor}th row')
            new_path = config.forest_path.replace('.las', f'_reduced_{reduction_factor}.{save_fmt}').replace('.laz', f'_reduced_{reduction_factor}.{save_fmt}')    
        
            for points in f.chunk_iterator(50_000_000):
                print(f'{sum([len(pts) for pts in all_data])} points total')
                points =points[::reduction_factor]
                chunk_data = get_attrs(points, header=f.header, terrain_or_veg_only=terrain_or_veg_only)
                all_data.append(chunk_data)
            try:
                data = np.vstack(all_data)
            except:
                breakpoint()
                print(f'Error stacking data, saving as las')
            if save_fmt == 'npz':
                try:
                    np.savez_compressed(new_path, points=data[:, :3], colors=data[:, 3:6], labels=data[:, 6])
                except:
                    breakpoint()
                    print(f'Error saving data, saving as las')
            elif save_fmt == 'las':
                new_pcd = laspy.create(point_format=f.header.point_format)
                new_pcd.x = data[:, 0]
                new_pcd.y = data[:, 1]
                new_pcd.z = data[:, 2]
                new_pcd.red = data[:, 3]
                new_pcd.blue = data[:, 4]
                new_pcd.green = data[:, 5]
                new_pcd.write(new_path)
            config.forest_path = new_path
        
    return data


def split_to_trees():
    data = np.load(f'/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/forest/WRRR_small.npz')['arr_0']
    # data = np.load(f'/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/forest/WRRR_small.npz')
    coords = data[:, :3]
    colors = data[:, 3:6]
    labels = data[:, 6]
    ulabels = np.unique(labels)
    datas = [(coords[labels==label],colors[labels==label]) for label in ulabels]
    for idt, (tree_coords, tree_colors) in enumerate(datas): np.zsave_compressed(f'/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr_small/pipeline/results/individual_trees/{idt}.npz', points=tree_coords,colors=tree_colors)

if __name__ == "__main__":
    metrics = configure_and_load_results(
                                data_dir='/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/',
                                target='unknown',
                                requested_metrics=['pw_preds'],
                                config_file='tree_learner_config.yaml')


    breakpoint()
    work_item = 'wrrr'
    # creating tiles 
    from tree_learn.util import get_config

    data_dir = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/'
    # data_dir = '/media/penguaman/writable/tree-learn/remote_data/'
    # results_dir = '/media/penguaman/data/results/epip/pipeline/'
    results_dir = data_dir + f'{work_item}/pipeline/'
    config_path = f"{results_dir}/tree_learner_config.yaml"
    config = get_config(config_path)
    # Starting dirs
    config = set_config_dirs(config, results_dir)
    logger = get_root_logger(os.path.join(results_dir, 'log_pipeline.txt'))
   


    # configure_and_load_results()



    # # if config.forest_path.endswith('.las'):
    # config.forest_path = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr/pipeline/forest_voxelized0.1/WoodRockyRiver1_reduced_4_filtered.npz'
    # data = read_in_steps_las(config, 
    #                         reduction_factor=10,
    #                         save_fmt = 'npz',)
    
    config.forest_path = '/media/penguaman/tosh2b/lidar_sync/ml_ops_tree_learn/wrrr/pipeline/forest_voxelized0.1/WoodRockyRiver1_reduced_4_filtered.npz'
    breakpoint()
    generate_tiles(config.sample_generation, config.forest_path, logger)
    breakpoint()
    config.forest_path = '/media/penguaman/data1/ml_ops_data_dir/wrrr_small/pipeline/forest/WRRR_small.npz'
    
    data = read_in_steps_las(config, 
                            reduction_factor=2,
                            save_fmt = 'npz',)
    breakpoint()
    color_coords_by_preds(data[:, :3], colors = data[:, 3:6])
    breakpoint()

    # Loading and viz results 
    data=np.load(f'/media/penguaman/data1/ml_ops_data_dir/wrrr_small/pipeline/forest/wrrr_small.npz')
    coords = data['arr_0'][:, :3]
    labels = data['arr_0'][:, 3]
    color_coords_by_preds(coords, labels)
    # results_dir = '/media/penguaman/writable/tree-learn/remote_data/wrrr/pipeline/'
    
    # pcd = file_to_o3d(f'{results_dir}/results/individual_trees/non_trees.las',
    #             draw = True)
    # breakpoint()
    data_dir = '/media/penguaman/data/ml_ops_data_dir/'
    data_set = 'wrrr'
    results_dir = data_dir + f'{data_set}/pipeline'
    config_path = f"{results_dir}/tree_learner_config.yaml"
    config = get_config(config_path)
    (data, coords, offset_predictions, offset_labels, 
    semantic_prediction_logits, semantic_labels, 
    instance_labels, backbone_feats, input_feats, 
    instance_preds, instance_preds_after_initial_clustering) = read_in_pointwise(config, results_dir)

    verticality = input_feats[:, -1]

    # cvar_min = .01
    # cvar_max = .1
    color_coords_by_preds(coords, backbone_feats[:,0])
    # color_coords_by_preds(coords, instance_preds, filter_func)
    breakpoint()

    results_dir = data_dir + 'wrrr_small/pipeline'
    pcd = file_to_o3d(f'{results_dir}/wrrr_small.npz',
                draw = True)
    breakpoint()
    
    # breakpoint()
        # for file_name, file_name_value in sub_dir_files.items():
        #     pcd = file_name_value['pcd']
            # labels = file_name_value['labels']
            # o3d.visualization.draw_geometries([pcd])

    # import laspy
    # from tree_learn.util import load_data
    # coords = load_data('/media/penguaman/code/code/ActualCode/ml_ops_tree_learn/remote_data/wrrr/vox/WoodRockyRiver1.npz')[:, :3]
    # instance_preds = np.load('pipeline/results/preds_to_return.npz')['arr_0']

