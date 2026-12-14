import numpy as np
from h5py import File
from pathlib import Path
from mlgiddetect.configuration import Config
from mlgiddetect.dataloader import pygid_results_dtype, get_results_array

def export_pygid_h5(config: Config, img_container):

    if img_container.config.INPUT_IMGPATH:
        filename = Path(img_container.config.OUTPUT_FOLDER) / (Path(img_container.config.INPUT_IMGPATH).stem + '.h5')
    else:
        filename = Path(img_container.config.OUTPUT_FOLDER) / "detection_results.h5"

    #append a numbering if file already exists:
    filename = next(filename.with_name(f"{filename.stem}_{i}{filename.suffix}") for i in range(1000) if not filename.with_name(f"{filename.stem}_{i}{filename.suffix}").exists())

    with File(filename, 'a') as f:
        source_path = f'{filename.stem}/data/analysis/frame' +  str(img_container.nr).zfill(5) +'/'
        data_group = f.create_group(f'{filename.stem}/data/')
        data_group.create_dataset('img_gid_q', data=img_container.raw_reciprocal[np.newaxis,:,:,])
        
        height, width = img_container.raw_reciprocal.shape
        if img_container.q_z_axis is not None and img_container.q_xy_axis is not None:
            q_z_axis, q_xy_axis = img_container.q_z_axis, img_container.q_xy_axis
        else:
            #image starts at q = 0 unless the q ranges were set in the config (GEO_QXY_RANGE / GEO_QZ_RANGE)
            q_z_range = config.GEO_QZ_RANGE if config.GEO_QZ_RANGE is not None else (0., img_container.q_z if img_container.q_z is not None else 2.7)
            q_xy_range = config.GEO_QXY_RANGE if config.GEO_QXY_RANGE is not None else (0., img_container.q_xy if img_container.q_xy is not None else 2.7)
            q_z_axis = np.linspace(*q_z_range, height)
            q_xy_axis = np.linspace(*q_xy_range, width)
        data_group.create_dataset('q_z', data=q_z_axis)
        data_group.create_dataset('q_xy', data=q_xy_axis)

        group = f.create_group(source_path)
        results_struct = get_results_array(img_container)
        group.create_dataset('detected_peaks', data=results_struct, dtype=pygid_results_dtype)