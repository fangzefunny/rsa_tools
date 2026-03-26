import time
import pickle
import numpy as np
from tqdm import tqdm
import multiprocessing as mp
import pingouin as pg

import scipy.stats as stats
from scipy.stats import pearsonr, spearmanr, false_discovery_control
from scipy.spatial.distance import squareform, pdist
from scipy.stats import ttest_1samp, linregress, zscore

from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.svm import SVR
from sklearn.dummy import DummyRegressor
from skimage.measure import label

import nibabel as nib
from nilearn.image import smooth_img

eps_ = 1e-16

tqdm_bar_format = "{l_bar}{bar:30} {percentage:3.0f}%|{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"

_SL_FMRI_DATA = None
_SL_MODEL_PREDS = None
_SL_KERNEL = None
_SL_K = None
_SL_S = None


def _init_sl_worker(fmri_data, model_preds, sl_kernel, k, s):
    global _SL_FMRI_DATA, _SL_MODEL_PREDS, _SL_KERNEL, _SL_K, _SL_S
    _SL_FMRI_DATA = fmri_data
    _SL_MODEL_PREDS = model_preds
    _SL_KERNEL = sl_kernel
    _SL_K = k
    _SL_S = s


def _run_sl_job(job):
    sub_id, x, y, z = job
    x0, y0, z0 = x * _SL_S, y * _SL_S, z * _SL_S
    x_neural = _SL_FMRI_DATA[
        :,
        sub_id,
        x0 : x0 + _SL_K,
        y0 : y0 + _SL_K,
        z0 : z0 + _SL_K,
    ]
    return _SL_KERNEL.fit((sub_id, x, y, z, x_neural, _SL_MODEL_PREDS))


def voxel_fdr_neuro_ra(pvals, p_threshold):
    """Voxelwise BH (NeuroRA `neurora.stuff.fdr_correct`)."""
    p = np.asarray(pvals, dtype=float)
    finite = ~np.isnan(p)
    n = int(finite.sum())
    if n == 0:
        return np.full_like(p, np.nan, dtype=float)
    flat = p[finite]
    index = np.argsort(flat)
    p_sorted = flat[index]
    p_adj_sorted = p_sorted * (n / np.arange(1, n + 1))
    p_adj = np.empty_like(flat)
    p_adj[index] = p_adj_sorted
    out = np.full_like(p, np.nan, dtype=float)
    out[finite] = p_adj
    result = np.full_like(p, np.nan, dtype=float)
    result[(p < p_threshold) & finite] = out[(p < p_threshold) & finite]
    return result


def get_t_stats(args):
    i, j, slice_data, baseline = args
    diff = slice_data - baseline
    t_stats, pval = ttest_1samp(diff, 0, axis=0, alternative="greater")
    return i, j, np.vstack([t_stats, pval]).T


def second_lvl_stats(corrs, sl_baseline=0, fisher_z=True, n_cpu=1):
    if isinstance(sl_baseline, (int, float)):
        sl_baseline = np.ones_like(corrs) * sl_baseline

    if fisher_z is True:
        corrs = 0.5 * np.log((1 + corrs) / (1 - corrs + eps_) + eps_)
        sl_baseline = 0.5 * np.log((1 + sl_baseline) / (1 - sl_baseline))

    jobs = []
    for i in range(corrs.shape[1]):
        for j in range(corrs.shape[2]):
            jobs.append((i, j, corrs[:, i, j], sl_baseline[:, i, j]))

    stats_out = np.full(corrs.shape[1:] + (2,), np.nan)
    print(f"\n\tParallel computing using {n_cpu} cores:")

    with mp.Pool(processes=n_cpu) as pool:
        with tqdm(
            total=len(jobs),
            desc="\tGetting group stats",
            bar_format=tqdm_bar_format,
            ascii=True,
        ) as pbar:
            for i, j, corr in pool.imap_unordered(
                get_t_stats,
                jobs,
                chunksize=max(1, len(jobs) // (n_cpu * 100)),
            ):
                stats_out[i, j] = corr
                pbar.update()

    return stats_out


def cluster_fdr(pvals, p_voxel=0.01, p_cluster=0.05, n_connect=1, n_permutations=1000, seed=1234):
    rng = np.random.RandomState(seed)
    p = np.asarray(pvals, dtype=float)
    px, py, pz = p.shape

    p01 = np.zeros((px, py, pz), dtype=float)
    p01[~np.isnan(p) & (p < p_voxel)] = 1.0

    flat_len = px * py * pz
    permutation_voxels = np.zeros(n_permutations, dtype=float)

    for k in tqdm(
        range(n_permutations),
        desc="\tCorrecting voxels (NeuroRA-style)",
        bar_format=tqdm_bar_format,
        ascii=True,
    ):
        pi = p01.reshape(-1).copy()
        idx = rng.permutation(flat_len)
        pi = pi[idx].reshape(px, py, pz)
        lbl = label(pi, connectivity=n_connect)
        sizes = np.bincount(lbl.ravel())
        permutation_voxels[k] = float(sizes[1:].max()) if sizes.size > 1 else 0.0

    permutation_voxels = np.sort(permutation_voxels)
    idx_thr = int(np.floor((1.0 - p_cluster) * n_permutations))
    idx_thr = min(max(0, idx_thr), n_permutations - 1)
    voxels_threshold = permutation_voxels[idx_thr]

    labels = label(p01, connectivity=n_connect)
    nclusters = int(labels.max())
    if nclusters == 0:
        return np.full((px, py, pz), np.nan, dtype=float)

    bc = np.bincount(labels.ravel())
    voxelsinluster = bc[1 : nclusters + 1].astype(np.float64)

    cluster_p = np.zeros(nclusters, dtype=float)
    for i in range(nclusters):
        combined = np.sort(np.append(permutation_voxels, voxelsinluster[i]))
        w = np.where(combined == voxelsinluster[i])[0]
        cluster_p[i] = (n_permutations - np.max(w)) / float(n_permutations) if w.size else 0.0

    cluster_fdr_p = false_discovery_control(cluster_p, method="bh")

    cluster_fdr_p_map = np.full((px, py, pz), np.nan, dtype=float)
    mask = (
        ~np.isnan(p)
        & (labels != 0)
        & (cluster_fdr_p[labels - 1] < p_voxel)
        & (voxelsinluster[labels - 1] >= voxels_threshold)
    )
    cluster_fdr_p_map[mask] = cluster_fdr_p[labels[mask] - 1]

    return cluster_fdr_p_map


def stats_to_nii(corrs, affine, size=(60, 60, 60), radius=4, stride=1, corr_mask=False, header=False, smooth=True):
    r, s = radius, stride
    i, j, k = np.meshgrid(
        np.arange(corrs.shape[0]),
        np.arange(corrs.shape[1]),
        np.arange(corrs.shape[2]),
        indexing="ij",
    )
    x, y, z = i * s + r, j * s + r, k * s + r

    img_nii = np.full(size, np.nan)
    img_nii[x, y, z] = corrs

    if corr_mask is not False:
        img_nii = np.where(corr_mask == 1, img_nii, np.nan)

    file = nib.Nifti1Image(img_nii, affine, header=header)
    return smooth_img(file, fwhm="fast") if smooth else file


class BasicKernel:
    def __init__(self, estimator, cv=False, mask="unmasked", scoring="pearsonr", **kwargs):
        self.masks = None if mask == "unmasked" else pickle.load(open(mask, "rb"))
        self.cv = cv if cv else None
        self.scoring = eval(scoring)
        self.estimator = estimator
        for k, v in kwargs.items():
            setattr(self, k, v)

    def standardize_and_mask(self, x):
        if self.masks is None:
            return zscore(x)
        return zscore(np.hstack([x[mask] for mask in self.masks]))

    def fit(self, x, y):
        raise NotImplementedError("The 'fit' method must be implemented.")


class RDM_regress(BasicKernel):
    def __init__(
        self,
        estimator,
        cv=False,
        mask="unmasked",
        scoring="pearsonr",
        pdist_metric="correlation",
        **kwargs,
    ):
        super().__init__(estimator, cv, mask, scoring, **kwargs)
        self.pdist_metric = pdist_metric
        self.verbose = f"RDM {estimator['fn']}"

    def fit(self, args):
        sub_id, x, y, z, x_neural, model_rdms = args
        x_neural = x_neural.reshape([x_neural.shape[0], -1])
        sl_rdm = squareform(pdist(x_neural, self.pdist_metric))
        neural_z = self.standardize_and_mask(sl_rdm)
        if np.isnan(neural_z).any():
            nan_beta = np.zeros([len(model_rdms)]) + np.nan
            return sub_id, x, y, z, nan_beta
        models_z = np.vstack([self.standardize_and_mask(m) for m in model_rdms]).T
        beta = self.regress(neural_z, models_z)
        return sub_id, x, y, z, beta

    def standardize_and_mask(self, x):
        if self.masks is None:
            return zscore(squareform(x, checks=False))
        return zscore(np.hstack([x[mask].reshape([-1]) for mask in self.masks]))

    def regress(self, y_neural, x_model):
        df = pg.linear_regression(x_model, y_neural, remove_na=True)
        return df.query("names!='Intercept'")["coef"].values


class Decoder(BasicKernel):
    def __init__(self, estimator, cv=False, mask="unmasked", scoring="pearsonr", **kwargs):
        super().__init__(estimator, cv, mask, scoring, **kwargs)
        self.verbose = f"{estimator['fn']} decoding"

    def fit(self, args):
        sub_id, x, y, z, x_neural, y_models = args
        x_neural = x_neural.reshape([x_neural.shape[0], -1])
        x_stand = self.standardize_and_mask(x_neural)
        valid_rows = ~np.isnan(x_stand).any(axis=1)
        if valid_rows.sum() < int(x_stand.shape[0] / 4):
            return sub_id, x, y, z, np.nan
        x_stand_valid = x_stand[valid_rows]
        rs = []
        for y_model in y_models:
            y_model_valid = y_model[valid_rows]
            y_hat = self.decode(x_stand_valid, y_model_valid)
            r, _ = self.scoring(y_model_valid, y_hat)
            rs.append(r)
        return sub_id, x, y, z, np.array(rs)

    def decode(self, x_neural, y_model):
        if self.cv is None:
            est = eval(self.estimator["fn"])(**self.estimator["hyper"])
            est.fit(x_neural, y_model)
            y_hat = est.predict(x_neural)
            if np.allclose(y_hat, y_hat[0]):
                y_hat += np.random.randn(*y_hat.shape) * 1e-16
            return y_hat

        spliter = eval(self.cv["fn"])(**self.cv["hyper"])
        y_hat = np.zeros_like(y_model)
        for train_index, test_index in spliter.split(x_neural):
            X_train, X_test = x_neural[train_index], x_neural[test_index]
            y_train = y_model[train_index]
            est = eval(self.estimator["fn"])(**self.estimator["hyper"])
            est.fit(X_train, y_train)
            y_hat[test_index] = est.predict(X_test)
        return y_hat


class Searchlight:
    def __init__(self, sl_kernel, radius=4, strides=1, n_paral=10):
        self.sl_kernel = sl_kernel
        self.k = radius * 2 + 1
        self.s = strides
        self.n_paral = n_paral

    def search_and_fit(self, fmri_data, model_preds):
        if len(np.shape(fmri_data)) != 5:
            print("\nThe shape of input for fmridata must be [n_phi, n_sub, nx, ny, nz].\n")
            return "Invalid input!"

        _, n_sub, nx, ny, nz = np.shape(fmri_data)

        n_x = int((nx - self.k) / self.s) + 1
        n_y = int((ny - self.k) / self.s) + 1
        n_z = int((nz - self.k) / self.s) + 1

        x_coords, y_coords, z_coords = np.meshgrid(np.arange(n_x), np.arange(n_y), np.arange(n_z), indexing="ij")
        coords = np.stack((x_coords, y_coords, z_coords), axis=-1).reshape(-1, 3)
        jobs = [(sub_id, int(x), int(y), int(z)) for sub_id in range(n_sub) for x, y, z in coords]

        sl_stats = np.full([n_sub, n_x, n_y, n_z, len(model_preds)], np.nan)
        print(f"\n\tParallel computing using {self.n_paral} cores:")

        chunksize = max(1, len(jobs) // (self.n_paral * 8))
        with mp.Pool(
            processes=self.n_paral,
            initializer=_init_sl_worker,
            initargs=(fmri_data, model_preds, self.sl_kernel, self.k, self.s),
        ) as pool:
            with tqdm(
                total=len(jobs),
                desc=f"\tSearchlight {self.sl_kernel.verbose}",
                bar_format=tqdm_bar_format,
                ascii=True,
            ) as pbar:
                for sub_id, x, y, z, stats_out in pool.imap_unordered(_run_sl_job, jobs, chunksize=chunksize):
                    sl_stats[sub_id, x, y, z] = stats_out
                    pbar.update()

        return sl_stats

