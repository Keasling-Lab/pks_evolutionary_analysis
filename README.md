# PKS Evolutionary Analysis

Per-residue conservation and pairwise coevolution for three polyketide synthase
proteins (`TR7`, `RimA` and `RimB_M1`) compared under two protein/genomic language
models:

| Model | Identifier | Source |
| --- | --- | --- |
| gLM2 | `gLM2_650M` | [`tattabio/gLM2_650M`](https://huggingface.co/tattabio/gLM2_650M) (HuggingFace) |
| ESM2 | `esm2_t33_650M_UR50D` | [`facebookresearch/esm`](https://github.com/facebookresearch/esm) (torch.hub) |

**Conservation** is the model's masked token distribution at each position where each
residue is masked in turn and the resulting logits over the 20 amino acids are
recorded, giving an `(L, 20)` matrix.

**Coevolution** is derived from the categorical Jacobian, following
[sokrypton/ColabBio](https://github.com/sokrypton/ColabBio). Perturbing position
*i* and measuring the change in predicted logits at position *j* gives a
4-tensor that is reduced to an `(L, L)` contact map by centering, symmetrising,
removing the diagonal and applying average product correction (APC).

## Quickstart

```zsh
uv sync --group notebook
uv run jupyter lab
```

Run `01`, `02`, `03` in order. They read the precomputed matrices committed in
`data/`, so they finish in seconds on CPU (no GPU, no model download).

## Layout

```
.
├── code/                                  # analysis (runs locally on CPU)
│   ├── 01-gLM2_analysis.ipynb             # gLM2 conservation + coevolution figures
│   ├── 02-ESM2_analysis.ipynb             # ESM2 equivalents
│   ├── 03-additional_sites.ipynb          # side-by-side model comparison at specific residues
│   └── utils.py                           # loaders, plotting helpers, DATA_DIR / FIG_DIR
├── colab/                                 # generation (runs on Colab with a GPU)
├── data/                                  # sequences + precomputed matrices
└── figures/                               # PNGs written by notebooks 01 and 02
```

## Data

| File | Contents |
| --- | --- |
| `seqs.faa` | The three query sequences: `TR7` (401 aa), `RimA` (1737 aa), `RimB_M1` (1547 aa) |
| `{seq}_conservation_logits_{model}.npz` | `(L, 20)` matrix — per-position logits over the amino-acid alphabet |
| `{seq}_coevolution_{model}.npz` | `(L, L)` matrix — pairwise coevolution scores |

`{model}` is either `gLM2_650M` or `esm2_t33_650M_UR50D`; `L` is the sequence
length. Each `.npz` holds a single `float32` array under the key `matrix`.

|  | TR7 | RimA | RimB_M1 |
| --- | --- | --- | --- |
| gLM2 conservation | yes | yes | yes |
| gLM2 coevolution | yes | yes | yes |
| ESM2 conservation | yes | yes | yes |
| ESM2 coevolution | yes | — | — |

Coevolution was only computed under ESM2 for `TR7`. `utils.load_matrices` omits
the `coevolution` key where the matrix does not exist, rather than setting it to
`None`, so a mistyped sequence name raises `KeyError` instead of silently
plotting an empty panel.

## Regenerating the matrices

Everything in `data/` was produced by the notebooks in `colab/`, which need a
GPU and download multi-gigabyte model weights. This step is *not* required to
reproduce the figures.

| Notebook | Model | Sequence embedded in the notebook |
| --- | --- | --- |
| `gLM2_coevolution_tr7.ipynb` | `tattabio/gLM2_650M` | `TR7` (401 aa) |
| `gLM2_coevolution_RimA.ipynb` | `tattabio/gLM2_650M` | `RimA` (1737 aa) |
| `gLM2_coevolution_RimB_M1.ipynb` | `tattabio/gLM2_650M` | `RimB_M1` (1547 aa) |
| `ESM2_coevolution_tr7.ipynb` | `esm2_t33_650M_UR50D` | `TR7` (401 aa) |
| `00-colab_generate_matrices.ipynb` | `esm2_t33_650M_UR50D` | `RimA` (1737 aa) |

The sequence is pasted into a cell rather than read from `seqs.faa`, so each
notebook holds only whichever sequence it was last run with — which is why no
notebook in the table carries `RimB_M1` under ESM2, though its conservation
matrix is committed. To regenerate a different protein, paste its sequence from
`data/seqs.faa` into the sequence cell and re-run.

The notebooks do **not** write the filenames used in `data/`. Each writes a
Colab-side `output/` directory holding `conservation_logits_{model}.txt` and
`coevolution_{model}.txt` — names that carry no sequence, so the gLM2 notebooks
all write the same two. Those files were renamed to the
`{seq}_{quantity}_{model}` convention on download and converted to `.npz`; that
conversion step is not part of this repository.

The gLM2 notebooks load the model through HuggingFace
(`AutoModelForMaskedLM.from_pretrained(..., trust_remote_code=True)`). The ESM2
notebooks load it through `torch.hub` and pull a `utils.py` from
[sokrypton/ColabBio](https://github.com/sokrypton/ColabBio) — a *different*
module from the `utils.py` in `code/`.

### Settings

The notebooks that generated the committed coevolution matrices all use the same
categorical-Jacobian post-processing:

| Setting | Value | Meaning |
| --- | --- | --- |
| `fast` | `True` | perturb only the mask token, rather than all 20 amino acids |
| `layer` | `None` | use output logits rather than an intermediate representation |
| `center` | `True` | mean-center the Jacobian along each axis |
| `symm` | `True` | symmetrise |
| `diag` | `remove` | zero the diagonal |
| `apc` | `True` | average product correction |

`00-colab_generate_matrices.ipynb` is the upstream ColabBio template and is saved
with `fast = False`, the full 20-amino-acid perturbation. Conservation logits are
unaffected — `fast` only enters the Jacobian computation — so this matters only
if you regenerate coevolution matrices with it, which would not match the
committed ones. Set `fast = True` to reproduce them.

`PARALLEL` controls how many masked positions are batched per forward pass and is
reduced for longer sequences to stay within GPU memory; it affects runtime only,
not results.

With `layer` set to an integer, the notebooks also emit the raw categorical
Jacobian as `jac_{model}.npy`, a `((L^2 - L)/2, 20, 20)` tensor whose pair index
is reconstructed with `np.triu_indices(L, 1)`. These run to ~1.2 GB for `RimA`
even at float16 and are gitignored — the `(L, L)` matrices in `data/` are the
committed derivative.

The `generate` dependency group in `pyproject.toml` lists the extra packages
those notebooks need (`torch`, `fair-esm`, `transformers`, `bokeh`, `tqdm`) for
reference, but they are normally installed by Colab itself:

```zsh
uv sync --group generate
```

## Residues of interest

| Sequence | Length | Positions |
| --- | --- | --- |
| `TR7` | 401 aa | 128, 173 |
| `RimA` | 1737 aa | 1044, 1519, 1531 |
| `RimB_M1` | 1547 aa | 417, 886, 1140, 1495 |

Position 173 of `TR7` gets dedicated conservation and coevolution panels in
notebooks 01 and 02; the rest are covered in `03-additional_sites.ipynb`.