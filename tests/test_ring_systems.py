from io import StringIO
import os

import pandas as pd
import useful_rdkit_utils as uru
from tqdm.auto import tqdm

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TEST_DIR)


def test_ring_system_finder(tmp_path):
    buff = r"""SMILES,InChI,Count
c1ccccc1,UHOVQNZJYSORNB-UHFFFAOYSA-N,12
c1c[nH]cn1,RAXXELZNTBOGNW-UHFFFAOYSA-N,3
C1CCNC1,RWRDLPDLKQPQOW-UHFFFAOYSA-N,2
C1CCOCC1,DHXVGJBLRPWPCS-UHFFFAOYSA-N,2
c1ccoc1,YLQBMQCUIZJEEH-UHFFFAOYSA-N,2
c1cc[nH]c1,KAESVJOAVNADME-UHFFFAOYSA-N,1
O=C1CCCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCCCCCN1,KVCRKKPGTYVCTI-UHFFFAOYSA-N,1
c1cscn1,FZWLAAWBMGSTSO-UHFFFAOYSA-N,1
c1ccc2ccccc2c1,UFWIBTONFRDIAS-UHFFFAOYSA-N,1
O=C1CCOC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CN1,KZHSFFMCPADVHH-UHFFFAOYSA-N,1
c1cc2ncncc2cn1,PLZDHJUUEGCXJH-UHFFFAOYSA-N,1
C1COCCN1,YNAVUWVOSKDBBP-UHFFFAOYSA-N,1
c1ccc2[nH]ccc2c1,SIKJAQJRHWYJAI-UHFFFAOYSA-N,1
O=C1O[C@H]2/C=C\CCC[C@H]3C=CCC[C@@H]3C[C@@]23O[C@@H]13,UPDVKQFEWFYNLP-FOQDBRFFSA-N,1
"""
    string_fs = StringIO(buff)
    expected_df = pd.read_csv(string_fs)

    chemreps_file = os.path.join(TEST_DIR, "test_chemreps.txt")
    output_csv = os.path.join(tmp_path, "ring_test.csv")
    uru.create_ring_dictionary(chemreps_file, output_csv)
    test_df = pd.read_csv(output_csv)
    test_df.sort_values(["SMILES","InChI"],inplace=True)
    test_df.reset_index(drop=True,inplace=True)
    expected_df.sort_values(["SMILES","InChI"],inplace=True)
    expected_df.reset_index(drop=True,inplace=True)
    pd.testing.assert_frame_equal(test_df, expected_df)


def test_ring_system_lookup(tmp_path):
    input_filename = os.path.join(REPO_DIR, "data", "test.smi")
    df = pd.read_csv(input_filename, sep=" ", names=["SMILES", "Name"])
    ring_csv = os.path.join(REPO_DIR, "data", "chembl_ring_systems.csv")
    ring_system_lookup = uru.RingSystemLookup(ring_file=ring_csv)
    min_freq_list = []
    for smi in tqdm(df.SMILES):
        freq_list = ring_system_lookup.process_smiles(smi)
        if len(freq_list):
            res = min([x[1] for x in freq_list])
        else:
            res = -1
        min_freq_list.append(res)
    df['min_freq'] = min_freq_list
    output_filename = os.path.join(tmp_path, "ring_freq_test.csv")
    df.to_csv(output_filename, index=False)
    assert os.path.exists(output_filename)


def test_ring_system_lookup_ignore_stereo(monkeypatch):
    ring_csv = os.path.join(REPO_DIR, "data", "chembl_ring_systems.csv")
    # Present in chembl_ring_systems.csv only with stereochemistry (no achiral row).
    bicyclic = "C1CO[C@@H]2CCN[C@@H]2C1"
    stereo_lookup = uru.RingSystemLookup(ring_file=ring_csv, ignore_stereo=False)
    nostereo_lookup = uru.RingSystemLookup(ring_file=ring_csv, ignore_stereo=True)
    stereo_count = stereo_lookup.process_smiles(bicyclic)[0][1]
    nostereo_count = nostereo_lookup.process_smiles(bicyclic)[0][1]
    assert stereo_count >= 532
    assert nostereo_count >= stereo_count

    captured_urls = []
    monkeypatch.setattr(
        uru.ring_systems.pystow,
        "ensure",
        lambda *args, **kwargs: captured_urls.append(kwargs["url"]) or ring_csv,
    )
    default_nostereo = uru.RingSystemLookup(ignore_stereo=True)
    assert captured_urls == [
        "https://raw.githubusercontent.com/PatWalters/useful_rdkit_utils/refs/heads/master/data/chembl_ring_systems.csv"
    ]
    assert default_nostereo.process_smiles(bicyclic)[0][1] == nostereo_count
