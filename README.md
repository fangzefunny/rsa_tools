# RSA-tools

Tools for fMRI representation similarity analysis (RSA).

This project builds on ideas and conventions from **[NeuroRA](https://github.com/ZitongLu1996/NeuroRA)** (Zitong Lu): searchlight-style RSA workflows, Fisher‑Z + group tests, and cluster / FDR-style correction patterns described in NeuroRA’s utilities. This repo is a separate implementation tailored to AFNI-first pipelines.

## Install

**From GitHub** (not PyPI; dependencies come from `pyproject.toml`):

```bash
python -m pip install "git+https://github.com/fangzefunny/rsa_tools.git"
```

Optional: pin a branch or tag:

```bash
python -m pip install "git+https://github.com/fangzefunny/rsa_tools.git@main"
```

**From a local clone** (non-editable):

```bash
python -m pip install .
```

**Or** install dependencies only (if you run from source without installing the package):

```bash
pip install -r requirements.txt
```

## Pipeline (order)

1. **`get_neural`** — AFNI BRIK → pickled tensors (`m2_betas_and_ts/`).

   ```bash
   python -m rsa_tools.get_neural --sub_lst CN046 --pth /path/to/project --stats beta
   ```

2. **`get_sl_stats`** — Subject-level searchlight → `m3_result/*.pkl`.

   ```bash
   python -m rsa_tools.get_sl_stats --sub_lst CN046 --pth /path/to/project --config config/config.json --voi penalty1
   ```

3. **`get_group_lvl_stats`** — Group-level stats and correction → `m3_result/*.nii`.

   ```bash
   python -m rsa_tools.get_group_lvl_stats --sub_lst CN046 CN047 --pth /path/to/project --config config/config.json --voi penalty1
   ```

**Optional:** **`loo_for_viz`** — Leave-one-out maps for visualization → `m4_loo/`.

```bash
python -m rsa_tools.loo_for_viz --sub_lst CN046 CN047 --pth /path/to/project --config config/config.json --voi penalty1
```
