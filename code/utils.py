from Bio import SeqIO
import pandas as pd
import seaborn as sns
import numpy as np
from scipy.special import softmax
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager
import warnings
from pathlib import Path

# Anchored to this file, not the CWD, so the notebooks resolve the same paths
# regardless of where the kernel was started. This file lives in code/, so the
# repository root is one level up.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / 'data'
FIG_DIR = REPO_ROOT / 'figures'

# Model identifiers, matching the {seq}_{quantity}_{model}.npz files in data/.
GLM2 = 'gLM2_650M'
ESM2 = 'esm2_t33_650M_UR50D'

np.random.seed(0)

# The published figures use Arial. It ships with macOS/Windows but not with most
# Linux distributions, where matplotlib would otherwise fall back silently and
# emit one warning per glyph. Recovery: fall back to DejaVu Sans (matplotlib's
# bundled default) and say so once, so the difference from the published figures
# is visible rather than buried in warning spam.
if 'Arial' in {f.name for f in font_manager.fontManager.ttflist}:
    mpl.rcParams['font.family'] = 'Arial'
else:
    mpl.rcParams['font.family'] = 'DejaVu Sans'
    warnings.warn(
        "Arial not found; falling back to DejaVu Sans. Figures will be "
        "correct but glyphs will not match the published versions. Install "
        "Arial (or the metric-compatible Liberation Sans) to match exactly.",
        stacklevel=2,
    )

sns.set_context("paper", rc={
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5
}) 

def load_sequences():
    """Return {sequence_id: sequence} for the three query proteins."""
    return {r.id: str(r.seq) for r in SeqIO.parse(DATA_DIR / 'seqs.faa', 'fasta')}


def load_matrices(model):
    """Load the precomputed matrices for one model.

    Returns {sequence_id: {'conservation': (L, 20), 'coevolution': (L, L)}}.

    Every sequence has a conservation matrix under both models, so a missing
    one is a broken checkout and raises. Coevolution was only computed under
    ESM2 for TR7; where it was never computed the 'coevolution' key is absent
    rather than None, so a typo raises KeyError instead of silently plotting
    an empty panel. Shapes are checked against seqs.faa.
    """
    if model not in (GLM2, ESM2):
        raise ValueError(f"unknown model {model!r}; expected {GLM2!r} or {ESM2!r}")

    sequences = load_sequences()
    data = {}
    for seq_id, sequence in sequences.items():
        length = len(sequence)

        conservation_path = DATA_DIR / f'{seq_id}_conservation_logits_{model}.npz'
        if not conservation_path.is_file():
            raise FileNotFoundError(
                f"missing conservation matrix {conservation_path} — every "
                f"sequence has one under both models; the checkout is incomplete"
            )
        conservation = np.load(conservation_path)['matrix']
        if conservation.shape != (length, 20):
            raise ValueError(
                f"{conservation_path.name} has shape {conservation.shape}, "
                f"expected {(length, 20)} for {seq_id} ({length} aa)"
            )
        data[seq_id] = {'conservation': conservation}

        # Absent for ESM2/RimA and ESM2/RimB_M1 by design: coevolution was only
        # computed under ESM2 for TR7.
        coevolution_path = DATA_DIR / f'{seq_id}_coevolution_{model}.npz'
        if coevolution_path.is_file():
            coevolution = np.load(coevolution_path)['matrix']
            if coevolution.shape != (length, length):
                raise ValueError(
                    f"{coevolution_path.name} has shape {coevolution.shape}, "
                    f"expected {(length, length)} for {seq_id} ({length} aa)"
                )
            data[seq_id]['coevolution'] = coevolution

    return data


def pssm_to_dataframe(pssm, esm_alphabet):
  sequence_length = pssm.shape[0]
  idx = [str(i) for i in np.arange(1, sequence_length + 1)]
  df = pd.DataFrame(pssm, index=idx, columns=list(esm_alphabet))
  df = df.stack().reset_index()
  df.columns = ['Position', 'Amino Acid', 'Probability']
  return df

def contact_to_dataframe(con):
  sequence_length = con.shape[0]
  idx = [str(i) for i in np.arange(1, sequence_length + 1)]
  df = pd.DataFrame(con, index=idx, columns=idx)
  df = df.stack().reset_index()
  df.columns = ['i', 'j', 'value']
  return df

def plot_conservation(data_dict, seq_id, notebook_id):
    logits = data_dict[seq_id]['conservation']
    pssm = softmax(logits,-1)
    df = pssm_to_dataframe(pssm, ALPHABET)
    df['Position'] = df['Position'].astype(int)
    g = sns.clustermap(df.pivot(index='Amino Acid',columns='Position',values='Probability'),
                cmap=sns.color_palette("Blues", as_cmap=True),
                yticklabels=True,cbar_kws=dict(label='Probability'),col_cluster=False,figsize=(6,3.5),dendrogram_ratio=(0.05),cbar_pos=(1, 0.25, 0.0125, 0.6))
    g.ax_heatmap.set(xticklabels=[],xticks=[],xlabel=None)
    plt.savefig(FIG_DIR / f'{notebook_id}-{seq_id}_conservation_plot.png',**FIG_PARAMS)
    
def plot_coevolution(data_dict, seq_id,ax=None):
    contacts = data_dict[seq_id]['coevolution']
    df = contact_to_dataframe(contacts)
    df[['i','j']] = df[['i','j']].astype(int)
    g = sns.heatmap(df.pivot(index='i',columns='j',values='value'),cmap='Blues',cbar=None,ax=ax)
    g.xaxis.set_visible(False)
    g.set(ylabel=seq_id,yticks=[],yticklabels=[])
    return g

FIG_PARAMS = dict(bbox_inches='tight',transparent=True,pad_inches=0,dpi=600)

ALPHABET = "AFILVMWYDEKRHNQSTGPC"
esm_alphabet = ['L','A','G','V','S','E','R','T','I','D','P','K','Q','N','F','Y','M','H','W','C']
ALPHABET_map = [esm_alphabet.index(a) for a in ALPHABET]