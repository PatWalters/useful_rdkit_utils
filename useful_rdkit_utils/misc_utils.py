import base64
import io
import os
from operator import itemgetter
from typing import List
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.rdchem import Mol
from rdkit.ML.Cluster import Butina
from rdkit.rdBase import BlockLogs
from rdkit.Chem import AllChem
from rdkit.Chem.rdFMCS import FindMCS


# ----------- Structure reading and cleanup

def smi2mol_with_errors(smi: str) -> Tuple[Mol, str]:
    """ Parse SMILES and return any associated errors or warnings

    RDKit writes parse errors to file descriptor 2 (C++ stderr), which is not
    captured by assigning to ``sys.stderr``, so the descriptor itself is
    temporarily redirected to a pipe while parsing.

    .. warning::
       File descriptor 2 is process-wide, so this function is **not thread-safe**:
       concurrent calls, or anything else writing to stderr while a call is in
       flight, will cross-contaminate. The pipe is also only drained after parsing
       returns, so output larger than the OS pipe buffer (typically 64 KB) would
       block. A single SMILES is far below that, but parsing is best kept to one
       thread.

    :param smi: input SMILES
    :return: tuple of RDKit molecule, warning or error
    """
    saved_fd = os.dup(2)
    read_fd, write_fd = os.pipe()
    os.dup2(write_fd, 2)
    try:
        try:
            mol = Chem.MolFromSmiles(smi)
        finally:
            os.dup2(saved_fd, 2)
            os.close(write_fd)
        chunks = []
        while True:
            chunk = os.read(read_fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
        err = b"".join(chunks).decode(errors="replace")
    finally:
        os.close(read_fd)
        os.close(saved_fd)
    return mol, err


def count_fragments(mol: Mol) -> int:
    """Count the number of fragments in a molecule

    :param mol: RDKit molecule
    :return: number of fragments
    """
    return len(Chem.GetMolFrags(mol, asMols=True))


def get_largest_fragment(mol: Mol) -> Mol:
    """Return the fragment with the largest number of atoms

    :param mol: RDKit molecule
    :raises ValueError: if mol is None or contains no atoms, and so has no fragments
    :return: RDKit molecule with the largest number of atoms
    """
    if mol is None:
        raise ValueError("Cannot get the largest fragment of None")
    frag_list = list(Chem.GetMolFrags(mol, asMols=True))
    if not frag_list:
        raise ValueError("Molecule has no fragments; it contains no atoms")
    frag_size_list = [(x.GetNumAtoms(), x) for x in frag_list]
    frag_size_list.sort(key=itemgetter(0), reverse=True)
    return frag_size_list[0][1]


# ----------- Clustering
# https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html
def taylor_butina_clustering(fp_list: List[DataStructs.ExplicitBitVect], dist_cutoff: float = 0.65) -> List[int]:
    """Cluster a set of fingerprints using the RDKit Taylor-Butina implementation

    :param fp_list: a list of fingerprints
    :param dist_cutoff: distance cutoff (1 - Tanimoto similarity); e.g. 0.65 keeps
        together compounds with Tanimoto similarity >= 0.35. Must be in (0, 1].
    :return: a list of cluster ids
    """
    if not 0.0 < dist_cutoff <= 1.0:
        raise ValueError("dist_cutoff must be in (0, 1]; note it is a distance (1 - Tanimoto similarity)")
    dists = []
    nfps = len(fp_list)
    for i in range(1, nfps):
        sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[:i])
        dists.extend([1 - x for x in sims])
    cluster_res = Butina.ClusterData(dists, nfps, dist_cutoff, isDistData=True)
    cluster_id_list = np.zeros(nfps, dtype=int)
    for cluster_num, cluster in enumerate(cluster_res):
        for member in cluster:
            cluster_id_list[member] = cluster_num
    return cluster_id_list.tolist()


# ----------- Atom tagging
def label_atoms(mol: Mol, labels: List[str]) -> Mol:
    """Label atoms when depicting a molecule

    :param mol: input molecule
    :param labels: labels, one for each atom
    :return: molecule with labels
    """
    [atm.SetProp('atomNote', "") for atm in mol.GetAtoms()]
    for atm in mol.GetAtoms():
        idx = atm.GetIdx()
        mol.GetAtomWithIdx(idx).SetProp('atomNote', f"{labels[idx]}")
    return mol


def tag_atoms(mol: Mol, atoms_to_tag: List[int], tag: str = "x") -> Mol:
    """Tag atoms with a specified string

    :param mol: input molecule
    :param atoms_to_tag: indices of atoms to tag
    :param tag: string to use for the tags
    :return: molecule with atoms tagged
    """
    [atm.SetProp('atomNote', "") for atm in mol.GetAtoms()]
    [mol.GetAtomWithIdx(idx).SetProp('atomNote', tag) for idx in atoms_to_tag]
    return mol


# ----------- Logging
def rd_shut_the_hell_up() -> None:
    """Make the RDKit be a bit more quiet

    :return: None
    """
    lg = RDLogger.logger()
    lg.setLevel(RDLogger.CRITICAL)


def demo_block_logs() -> None:
    """An example of another way to turn off RDKit logging

    :return: None
    """
    block = BlockLogs()
    # do stuff
    del block


# ----------- Image generation
def boxplot_base64_image(dist: np.ndarray, x_lim: Tuple[int, int] = (0, 10)) -> str:
    """
    Plot a distribution as a seaborn boxplot and save the resulting image as a base64 image.

    :param dist: The distribution data to plot.
    :param x_lim: The x-axis limits for the boxplot.
    :return: The base64 encoded image string.
    """
    sns.set(rc={'figure.figsize': (3, 1)})
    sns.set_style('whitegrid')
    ax = sns.boxplot(x=dist)
    ax.set_xlim(x_lim[0], x_lim[1])
    s = io.BytesIO()
    plt.savefig(s, format='png', bbox_inches="tight")
    plt.close()
    s = base64.b64encode(s.getvalue()).decode("utf-8").replace("\n", "")
    return '<img align="left" src="data:image/png;base64,%s">' % s


def mol_to_base64_image(
    mol: Chem.Mol,
    target: str = "html",
    pattern_mol: Chem.Mol = None,
    width: int = 300,
    height: int = 150
) -> str:
    """
    Convert an RDKit molecule to a base64 encoded image string, optionally highlighting atoms matching a SMARTS pattern.

    :param mol: RDKit molecule to convert.
    :param target: Target format for the image, either "html" or "altair".
    :param pattern_mol: Molecule created from Chem.MolFromSmarts to highlight matching atoms.
    :param width: Width of the image in pixels.
    :param height: Height of the image in pixels.
    :return: Base64 encoded image string.
    """
    highlight_atoms = []
    if pattern_mol is not None:
        match = mol.GetSubstructMatch(pattern_mol)
        if match:
            highlight_atoms = list(match)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    drawer.DrawMolecule(mol, highlightAtoms=highlight_atoms)
    drawer.FinishDrawing()
    text = drawer.GetDrawingText()
    im_text64 = base64.b64encode(text).decode('utf8')
    if target == "html":
        img_str = f"<img src='data:image/png;base64, {im_text64}'/>"
    elif target == "altair":
        img_str = f"data:image/png;base64,{im_text64}"
    else:
        raise ValueError("Target must be 'html' or 'altair'.")
    return img_str


def smi_to_base64_image(
    smiles: str,
    target: str = "html",
    width: int = 300,
    height: int = 150
) -> str:
    """
    Convert a SMILES string to a base64 encoded image string.

    :param smiles: SMILES string to convert.
    :param target: Target format for the image, either "html" or "altair".
    :param width: Width of the image in pixels.
    :param height: Height of the image in pixels.
    :return: Base64 encoded image string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string {smiles}.")
    return mol_to_base64_image(mol, target=target, width=width, height=height)


# ----------- Align molecules
def remove_dummy_atoms(mol: Chem.Mol) -> Chem.Mol:
    """
    Remove dummy atoms (atomic number 0) from an RDKit molecule.

    :param mol: RDKit molecule from which to remove dummy atoms.
    :type mol: rdkit.Chem.Mol
    :return: RDKit molecule with dummy atoms removed.
    :rtype: rdkit.Chem.Mol
    """
    rwmol = Chem.RWMol(mol)
    remove_list = [atm.GetIdx() for atm in rwmol.GetAtoms() if atm.GetAtomicNum() == 0]
    for atm_id in sorted(remove_list, reverse=True):
        atm = rwmol.GetAtomWithIdx(atm_id)
        for bnd in atm.GetBonds():
            nbr = bnd.GetOtherAtom(atm)
            if nbr.GetAtomicNum() != 0 and (
                (nbr.GetIsAromatic() and nbr.GetAtomicNum() != 6) or nbr.GetNoImplicit()
            ):
                nbr.SetNumExplicitHs(nbr.GetNumExplicitHs() + int(round(bnd.GetValenceContrib(nbr))))
        rwmol.RemoveAtom(atm_id)
    Chem.SanitizeMol(rwmol)
    return Chem.Mol(rwmol)


def align_mols_to_template(template_smiles, smiles_list):
    """
    Aligns a list of molecules to a template molecule defined by its SMILES string.

    Removes dummy atoms (atomic number 0) from the template, generates 2D coordinates,
    and aligns each molecule in the input list to the template structure.

    :param template_smiles: SMILES string of the template molecule.
    :param smiles_list: List of SMILES strings to align.
    :return: List of aligned RDKit molecule objects.
    """
    scaffold_mol = (Chem.MolFromSmiles(template_smiles))
    # remove dummy atoms from the scaffold molecule
    scaffold_mol = remove_dummy_atoms(scaffold_mol)
    # generate 2D coordinates for the scaffold molecule
    AllChem.Compute2DCoords(scaffold_mol)
    # generate RDKit molecules for the input structures
    mol_list = [Chem.MolFromSmiles(x) for x in smiles_list]
    # generate aligned structures
    [AllChem.GenerateDepictionMatching2DStructure(m, scaffold_mol) for m in mol_list]
    return mol_list


def mcs_align(smiles_list):
    """
    Aligns a list of molecules to their Maximum Common Substructure (MCS).

    Converts SMILES strings to RDKit molecules, finds the MCS (restricted to complete rings),
    generates 2D coordinates for the MCS template, and aligns all molecules to this template.

    :param smiles_list: List of SMILES strings to align.
    :type smiles_list: list[str]
    :return: List of aligned RDKit molecule objects.
    :rtype: list[rdkit.Chem.Mol]
    """
    # convert the SMILES to RDKit molecules
    mol_list = [Chem.MolFromSmiles(x) for x in smiles_list]
    # define the parameters for the MCS calculation, if we're aligning it's important that the MCS only contains complete rings
    params = Chem.rdFMCS.MCSParameters()
    params.BondCompareParameters.CompleteRingsOnly = True
    params.AtomCompareParameters.CompleteRingsOnly = True
    # find the MCS
    mcs = FindMCS(mol_list, params)
    # get query molecule from the MCS, we will use this as a template for alignment
    qmol = mcs.queryMol
    # generate coordinates for the template
    AllChem.Compute2DCoords(qmol)
    # generate coordinates for the molecules using the template
    [AllChem.GenerateDepictionMatching2DStructure(m, qmol) for m in mol_list]
    # Draw the molecules, highlighting the MCS
    return mol_list


__all__ = [
    "smi2mol_with_errors",
    "count_fragments",
    "get_largest_fragment",
    "taylor_butina_clustering",
    "label_atoms",
    "tag_atoms",
    "rd_shut_the_hell_up",
    "demo_block_logs",
    "boxplot_base64_image",
    "mol_to_base64_image",
    "smi_to_base64_image",
    "remove_dummy_atoms",
    "align_mols_to_template",
    "mcs_align",
]
