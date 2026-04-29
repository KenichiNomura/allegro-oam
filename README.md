# Allegro OAM Training Notes

This repo is intended for training an Allegro foundation potential in the same
style as the `Allegro-OAM-L` model listed on Matbench Discovery:

1. Pretrain Allegro on `OMat24`.
2. Fine-tune on `sAlex + MPtrj`.
3. Package and compile the final NequIP/Allegro model for ASE or LAMMPS.
4. Evaluate on Matbench Discovery / WBM if leaderboard submission is the goal.

The public `Allegro-OAM-L` entry reports training on
`OMat24 + sAlex + MPtrj`, 9.7M parameters, E/F/stress targets, and a 7 A cutoff.
The NequIP/Allegro model card describes the recipe as OMat24 pretraining
followed by fine-tuning on sAlex and MPtrj.

References:

- Matbench Discovery models: <https://matbench-discovery.materialsproject.org/models>
- Allegro-OAM-L model card: <https://www.nequip.net/models/mir-group/Allegro-OAM-L%3A0.1>
- NequIP/Allegro foundation model release: <https://zenodo.org/records/16980200>
- OMat24 and sAlex dataset card: <https://huggingface.co/datasets/facebook/OMAT24>
- MPtrj dataset: <https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842>
- NequIP workflow: <https://nequip.readthedocs.io/en/latest/guide/getting-started/workflow.html>
- NequIP fine-tuning: <https://nequip.readthedocs.io/en/develop/guide/training-techniques/fine_tuning.html>

## Dependency Setup

Use the NequIP Allegro package from PyPI, which is named `nequip-allegro`.
Do not use the unrelated PyPI package named `allegro`.

```bash
export UV_CACHE_DIR=/tmp/$USER/uv-cache
export MPLCONFIGDIR=/tmp/$USER/mpl

uv remove allegro
uv add nequip-allegro fairchem-core pymatgen matbench-discovery
```

The local project includes raw download and FAIRChem-to-NequIP conversion
scripts. Training configs still need to be added before full training can run.

## Data Sources

OMat24 and sAlex are distributed as FAIRChem ASE-LMDB datasets. They can be read
with `fairchem.core.datasets.AseDBDataset`.

Key sizes from the dataset cards:

- `OMat24` train: 100,824,585 frames
- `OMat24` validation: 1,025,361 frames
- `OMat24` 1M subsplit: 1,009,850 train frames, intended for iteration
- `sAlex` train: 10,447,765 frames
- `sAlex` validation: 553,218 frames
- `MPtrj`: 1,580,395 structures with energies, forces, stresses, and magmoms

Do not start with the full OMat24 dataset. First run the complete conversion,
training, checkpointing, packaging, and validation loop on the OMat24 1M
subsplit. Scale to full OMat24 only after throughput, memory use, restart logic,
and validation logging are stable.

## Data Conversion

NequIP training should consume `AtomicDataDict` records, ideally stored as
NequIP LMDB files for large-scale training.

This repo includes a converter for the FAIRChem ASE-LMDB archives:

```bash
export UV_CACHE_DIR=/tmp/$USER/uv-cache
export MPLCONFIGDIR=/tmp/$USER/mpl

# Smoke test: convert 20 frames from one OMat24 1M subdataset.
uv run python scripts/convert_fairchem_aselmdb_to_nequip_lmdb.py \
  --src-root data/extracted/omat24_1m \
  --out-dir data/nequip_lmdb/smoke \
  --splits train \
  --subdatasets rattled-relax \
  --limit 20 \
  --map-size-gb 1 \
  --workers 2

# Full OMat24 1M pretraining split conversion.
uv run python scripts/convert_fairchem_aselmdb_to_nequip_lmdb.py \
  --src-root data/extracted/omat24_1m \
  --out-dir data/nequip_lmdb/omat24_1m \
  --splits train val \
  --map-size-gb 64 \
  --workers 8 \
  --worker-chunksize 128

# sAlex uses many *.aselmdb files directly under train/ and val/.
# After extracting both sAlex archives into data/extracted/salex:
uv run python scripts/convert_fairchem_aselmdb_to_nequip_lmdb.py \
  --src-root data/extracted/salex \
  --out-dir data/nequip_lmdb/salex \
  --splits train val \
  --map-size-gb 256 \
  --workers 8 \
  --worker-chunksize 128
```

The output files are:

- `data/nequip_lmdb/omat24_1m/train.nequip.lmdb`
- `data/nequip_lmdb/omat24_1m/val.nequip.lmdb`
- `data/nequip_lmdb/salex/train.nequip.lmdb`
- `data/nequip_lmdb/salex/val.nequip.lmdb`

LMDB files may appear as large as `--map-size-gb` in `ls -lh`; on this
filesystem they are sparse, so `du -h` is the better check for real disk use.
The converter keeps LMDB writing single-process and parallelizes only reading
and `ASE Atoms` to `AtomicDataDict` conversion. The default backend is
`--parallel-backend threads`, which avoids PyTorch tensor IPC issues on this
cluster. If process-based conversion is supported on another machine, it can be
tried with `--parallel-backend processes`.

Recommended conversion path:

1. OMat24/sAlex:
   - Read with `fairchem.core.datasets.AseDBDataset`.
   - Retrieve ASE `Atoms` with `dataset.get_atoms(index)`.
   - Convert to NequIP using `nequip.data.from_ase`.
   - Write with `nequip.data.dataset.NequIPLMDBDataset.save_from_iterator`.

2. MPtrj:
   - Read the Figshare JSON.
   - Convert each pymatgen `Structure` to ASE `Atoms`.
   - Attach total energy, forces, and stress labels.
   - Convert to NequIP using `nequip.data.from_ase`.
   - Write with `NequIPLMDBDataset.save_from_iterator`.

Important MPtrj detail: MPtrj stress is documented in kBar. Convert stress to
the units expected by the training config before training stress. NequIP/ASE
stress workflows commonly use eV/A^3.

## Model Recipe

Use the public `Allegro-OAM-L` hyperparameters as the starting point:

- `r_max`: 7 A
- `l_max`: 3
- `num_tensor_features`: 64
- `num_layers`: 4
- `parity`: false
- `allegro_mlp_hidden_layers_depth`: 2
- `allegro_mlp_hidden_layers_width`: 1024
- `tp_path_channel_coupling`: true
- `ZBL`: false, matching the public card

The NequIP/Allegro stack is configured with YAML and launched through
`nequip-train`. A full production config should include:

- `run: [train, test]`
- `nequip.data.datamodule.NequIPDataModule`
- `nequip.data.dataset.NequIPLMDBDataset` inputs
- `ChemicalSpeciesToAtomTypeMapper`
- `NeighborListTransform` with the same cutoff as the model
- `nequip.train.EMALightningModule`
- `EnergyForceStressLoss`
- checkpointing through `lightning.pytorch.callbacks.ModelCheckpoint`
- validation/test metrics for energy, forces, and stress

For fine-tuning from a packaged OMat24-pretrained model, use
`nequip.model.ModelFromPackage` and keep the original atom type mapping and
cutoff. NequIP provides resolvers for this pattern:

```yaml
pretrained_package: models/allegro-omat-pretrain.nequip.zip
model_type_names: ${type_names_from_package:${pretrained_package}}
cutoff_radius: ${cutoff_radius_from_package:${pretrained_package}}

training_module:
  model:
    _target_: nequip.model.ModelFromPackage
    package_path: ${pretrained_package}
```

## Training Workflow

Use this as the high-level command sequence once configs and converted data are
in place:

```bash
# 1. Pretrain on OMat24
uv run nequip-train -cp configs -cn allegro_omat_pretrain.yaml

# 2. Package the best OMat24 checkpoint
uv run nequip-package build \
  outputs/.../best.ckpt \
  models/allegro-omat-pretrain.nequip.zip

# 3. Fine-tune on sAlex + MPtrj
uv run nequip-train -cp configs -cn allegro_oam_finetune.yaml

# 4. Package the final OAM model
uv run nequip-package build \
  outputs/.../best.ckpt \
  models/allegro-oam.nequip.zip

# 5. Compile for ASE on the target GPU environment
uv run nequip-compile \
  models/allegro-oam.nequip.zip \
  models/allegro-oam-ase.nequip.pt2 \
  --mode aotinductor \
  --device cuda \
  --target ase
```

Compile in the same hardware/software environment where the model will run.
Choose either the Triton or CuEquivariance acceleration path according to the
installed stack; do not enable both at the same time.

## Practical Scaling Notes

Full OAM-scale training is an HPC, multi-GPU workload. Before using the full
OMat24 dataset, confirm the following on the 1M subsplit:

- Converted LMDB files can be read by multi-worker PyTorch dataloaders.
- Neighbor-list construction fits in GPU memory at the chosen batch size.
- Training checkpoints can restart cleanly.
- Validation metrics are stable and logged.
- Energy, force, and stress units are consistent across OMat24, sAlex, and MPtrj.
- The fine-tuning config uses a lower learning rate than the pretraining config.

The most likely failure modes are data unit mismatches, stress sign/convention
mismatches, overly large batches after neighbor-list construction, and mixing
datasets with different energy references without carefully updating per-type
energy shifts.
