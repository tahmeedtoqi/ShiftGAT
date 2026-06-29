from shiftgat.common import *
from shiftgat.data.NMRDataset3D import NMRDataset3D
from shiftgat.training.train_multiseed import train_multiseed


def train_ablation_variant(df_clean, conf_cache, train_idxs, val_idxs, test_idxs,
                           device, save_dir, mask_hyb=False, mask_arom=False,
                           mask_ring=False, mask_3d=False,
                           seeds=(42, 123, 7), epochs=100, patience=25,
                           resume=False, checkpoint_dir=None):
    """
    Build a feature-masked dataset and retrain from scratch.
    Returns mean ± std MAE across seeds.
    """
    dataset = NMRDataset3D(df_clean, conf_cache,
                           mask_hyb=mask_hyb, mask_arom=mask_arom,
                           mask_ring=mask_ring, mask_3d=mask_3d)
    tag = (f"abl_hyb{int(mask_hyb)}_arom{int(mask_arom)}"
           f"_ring{int(mask_ring)}_3d{int(mask_3d)}")
    return train_multiseed(dataset, train_idxs, val_idxs, test_idxs,
                           device, seeds=seeds, epochs=epochs,
                           patience=patience, save_dir=save_dir, tag=tag,
                           resume=resume, checkpoint_dir=checkpoint_dir)
