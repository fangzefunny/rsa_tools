import argparse
import os
import pickle
import subprocess

import nibabel as nib
import numpy as np
from tqdm import tqdm

tqdm_bar_format = "{l_bar}{bar:30} {percentage:3.0f}%|{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Convert AFNI BRIK stats into PKL tensors.")
    p.add_argument("--sub_lst", help="all scan sessions", nargs="+", required=True)
    p.add_argument("--stats", help="stat type", type=str, default="beta")
    p.add_argument("--pth", help="base path", type=str, required=True)
    return p


def main(argv=None) -> None:
    args = build_argparser().parse_args(argv)

    for sub_id in tqdm(
        args.sub_lst,
        desc=f"Acquiring {args.stats}".rjust(15),
        unit="subject",
        bar_format=tqdm_bar_format,
    ):
        beta_name = f"{args.pth}/m2_betas_and_ts/{sub_id}.fmri_volume_{args.stats}.pkl"
        if os.path.exists(beta_name):
            continue

        flst = [
            ".".join(f.split(".")[:-1])
            for f in os.listdir(f"{args.pth}/m1_first_lvl")
            if sub_id in f
        ]
        flst = np.sort(np.unique(flst)).tolist()
        stats_lst = []
        for fn in flst:
            fname = f"{args.pth}/m1_first_lvl/{fn}.BRIK"
            if not os.path.exists(fname):
                print(f"\t{fname} not existed, check 3dDeconvolve")
                continue
            oname = f"{args.pth}/m1_first_lvl/rm.{fn}.nii.gz"
            print(f"\n\t{fn}: BRIK to PKL...")
            subprocess.run(["3dAFNItoNIFTI", "-prefix", oname, fname], check=False)
            result_data = nib.load(oname).get_fdata().copy()
            n_stats = result_data.shape[-1] - 2
            start_idx = 4 if args.stats == "beta" else 5
            ind = np.arange(start_idx, n_stats, 2).tolist()
            stats_lst.append(result_data[..., ind].copy())
            subprocess.run(["rm", oname], check=False)

        if not stats_lst:
            print(f"\tNo valid AFNI stats found for {sub_id}")
            continue
        stats = np.concatenate(stats_lst, axis=-1) if len(stats_lst) > 1 else stats_lst[0]
        # Keep your original layout when stats is already 5D.
        # Commonly, AFNI→NIfTI gives 4D: (nx, ny, nz, n_phi). In that case we adapt it to
        # the Searchlight expected shape: (n_phi, n_sub, nx, ny, nz).
        if stats.ndim == 5:
            # your code path
            stats = np.transpose(stats, (4, 3, 0, 1, 2))
        elif stats.ndim == 4:
            stats = np.transpose(stats, (3, 0, 1, 2))  # (n_phi, nx, ny, nz)
            stats = stats[:, None, ...]                # (n_phi, 1, nx, ny, nz)
        else:
            raise ValueError(f"Unexpected stats ndim={stats.ndim} for {sub_id}. shape={stats.shape}")
        print(f"\t{sub_id} stats shape: {stats.shape}")
        with open(beta_name, "wb") as handle:
            pickle.dump(stats, handle)


if __name__ == "__main__":
    main()

