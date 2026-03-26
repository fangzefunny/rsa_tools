import argparse
import json
import pickle

import nibabel as nib
import numpy as np

from rsa_tools.sl_tools import cluster_fdr, second_lvl_stats, stats_to_nii


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Leave-one-out group stats for visualization.")
    p.add_argument("--sub_lst", help="all scan sessions", nargs="+", required=True)
    p.add_argument("--pth", help="base path", type=str, required=True)
    p.add_argument("--stats", help="stats type", type=str, default="beta")
    p.add_argument("--voi", help="variable of interest", type=str, default="penalty1")
    p.add_argument("--config", help="configuration JSON", type=str, default="config")
    return p


def main(argv=None) -> None:
    args = build_argparser().parse_args(argv)

    with open(args.config, "r") as handle:
        config = json.load(handle)[args.voi]

    model_name_str = "-".join(config["models"])
    mask_str = "unmasked" if config["sl_kernel"]["masked"] == "unmasked" else "masked"
    sl_stats_name = f"{args.pth}/m3_result/{args.stats}_{args.voi}-{mask_str}"
    sl_stats_name += f'-{config["sl_kernel"]["estimator"]["fn"]}-{model_name_str}.pkl'
    print(sl_stats_name)
    with open(sl_stats_name, "rb") as handle:
        sl_stats = pickle.load(handle)

    if config["sl_baseline"]:
        with open(args.config, "r") as handle:
            bconfig = json.load(handle)[f"{args.voi}-baseline"]
        sl_base_name = f"{args.pth}/m3_result/{args.stats}_{args.voi}-baseline-{mask_str}"
        sl_base_name += f'-{bconfig["sl_kernel"]["estimator"]["fn"]}-{model_name_str}.pkl'
        with open(sl_base_name, "rb") as f:
            sl_baselines = pickle.load(f)
    else:
        sl_baselines = 0

    p_voxel, p_cluster = config["p_voxel"], config["p_cluster"]
    tar_model = config["tar_model"]
    tar_idx = config["models"].index(tar_model)

    for si, sub_id in enumerate(args.sub_lst):
        print(f"\nSub_id: {sub_id}, progress: {si*100/len(args.sub_lst):.2f}%")
        tmp_sl_stats = sl_stats.copy()
        tmp_sl_stats.pop(sub_id)
        if config["sl_baseline"]:
            tmp_sl_baselines = sl_baselines.copy()
            tmp_sl_baselines.pop(sub_id)

        corrs_lvl_1 = np.vstack([tmp_sl_stats[sid][..., tar_idx].copy() for sid in tmp_sl_stats.keys()])
        if config["sl_baseline"]:
            sl_baseline = np.vstack([tmp_sl_baselines[sid][..., tar_idx].copy() for sid in tmp_sl_stats.keys()])
        else:
            sl_baseline = np.zeros_like(corrs_lvl_1)

        corrs_lvl_2 = second_lvl_stats(
            corrs_lvl_1,
            fisher_z=config["fisher_z"],
            sl_baseline=sl_baseline,
            n_cpu=10,
        )
        p = corrs_lvl_2[..., 1]
        n_sig_pre = (p[~np.isnan(p)] < p_voxel).sum()
        print(f"\t{n_sig_pre} voxels to be corrected")

        correct_p = (
            cluster_fdr(corrs_lvl_2[..., 1], p_voxel=p_voxel, p_cluster=p_cluster, n_connect=1)
            if n_sig_pre > 0
            else np.full_like(p, np.nan)
        )
        correct_mask_p = ~np.isnan(correct_p)
        corr_corrected = np.where(correct_mask_p, corrs_lvl_2[..., 0], np.nan)
        n_sig_post = np.sum(correct_mask_p)
        print(f"\t{n_sig_post} valid voxels remained after FDR correction, {n_sig_pre-n_sig_post} removed")

        fname = f"{args.pth}/src/utils/group_mask.7.nii"
        f = nib.load(fname)
        corr_mask, affine, header = f.get_fdata(), f.affine, f.header
        nii_file = stats_to_nii(
            corr_corrected,
            affine,
            corr_mask=corr_mask,
            header=header,
            size=corr_mask.shape,
            radius=config["radius"],
            smooth=True,
        )

        n_model = len(config["models"])
        mask_str = "unmasked" if config["sl_kernel"]["masked"] == "unmasked" else "masked"
        out_name = f"{args.stats}_{args.voi}.{mask_str}.group_lvl_stats"
        out_name += f'.{config["sl_kernel"]["estimator"]["fn"]}.{n_model}model-{tar_model}.loo_{sub_id}.nii'
        nib.save(nii_file, f"{args.pth}/m4_loo/{out_name}")


if __name__ == "__main__":
    main()

