import argparse
import json
import os
import pickle

import numpy as np

from rsa_tools.sl_tools import Decoder, RDM_regress, Searchlight


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Subject-level searchlight RSA stats.")
    p.add_argument("--sub_lst", help="all scan sessions", nargs="+", required=True)
    p.add_argument("--pth", help="base path", type=str, required=True)
    p.add_argument("--stats", help="stats type", type=str, default="t")
    p.add_argument("--voi", help="variable of interest", type=str, default="penalty1")
    p.add_argument("--config", help="config JSON path", type=str, default="config")
    p.add_argument("--n_paral", help="searchlight workers", type=int, default=10)
    return p


def main(argv=None) -> None:
    args = build_argparser().parse_args(argv)

    with open(args.config, "r") as handle:
        config = json.load(handle)[args.voi]

    model_name_str = "-".join(config["models"])
    mask_str = "unmasked" if config["sl_kernel"]["masked"] == "unmasked" else "masked"
    sl_stats_name = f"{args.pth}/m3_result/{args.stats}_{args.voi}-{mask_str}"
    sl_stats_name += f'-{config["sl_kernel"]["estimator"]["fn"]}-{model_name_str}.pkl'
    print(f"\nSaving to {sl_stats_name}")

    print(f"Runing {args.voi} for: {config['models']}")
    model_pred_lst = {}
    for sub_id in args.sub_lst:
        model_rdms = []
        for m in config["models"]:
            voi = args.voi.split("-")[0]
            model_rdm_name = f"{args.pth}/src/{m}/{voi}-mle.pkl"
            with open(model_rdm_name, "rb") as handle:
                m_rdms = pickle.load(handle)
            model_rdms.append(m_rdms[sub_id].copy())
        model_pred_lst[sub_id] = model_rdms

    kconfig = config["sl_kernel"]
    sl_kernel = eval(kconfig["kernel_type"])(
        estimator=kconfig["estimator"],
        cv=kconfig["cv"],
        mask=kconfig["masked"],
        scoring=kconfig["scoring"],
    )
    print(f"\nSL Estimator: {sl_kernel.estimator}, CV: {sl_kernel.cv}")

    sl = Searchlight(sl_kernel, radius=config["radius"], n_paral=args.n_paral)

    if os.path.exists(sl_stats_name):
        with open(sl_stats_name, "rb") as handle:
            sl_stats = pickle.load(handle)
        done_sub_lst = list(sl_stats.keys())
    else:
        done_sub_lst = []
        sl_stats = {}
    n_done = len(done_sub_lst)

    for sub_id in args.sub_lst:
        if sub_id in done_sub_lst:
            continue

        stats_name = f"{args.pth}/m2_betas_and_ts/{sub_id}.fmri_volume_{args.stats}.pkl"
        with open(stats_name, "rb") as handle:
            sub_fmri_data = pickle.load(handle)

        print(
            f"\nSub_id: {sub_id}, #Features: {sub_fmri_data.shape[0]}, "
            f"Progress: {(n_done*100)/len(args.sub_lst):.2f}%"
        )

        model_preds = model_pred_lst[sub_id]
        sl_paral = sl.search_and_fit(sub_fmri_data, model_preds)
        print(f"\tSL stats dims: {sl_paral.shape}")

        sl_stats[sub_id] = sl_paral
        with open(sl_stats_name, "wb") as handle:
            pickle.dump(sl_stats, handle)
        n_done += 1


if __name__ == "__main__":
    main()

