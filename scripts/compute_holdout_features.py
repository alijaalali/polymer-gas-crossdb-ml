import sys, csv, re
sys.path.insert(0, '/tmp/tb_extract')
from parse_multicomp import parse_entry
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
import numpy as np

DESC_NAMES = [name for name, _ in Descriptors.descList]
N_BITS = 2048
RADIUS = 2

def get_components(smiles_field):
    if '|' in smiles_field or any(k in smiles_field for k in ['COPOLYMER','BLEND','GRAFT','PRECURSOR']):
        return parse_entry(smiles_field)
    return [(1.0, smiles_field)]

def mol_descriptors(mol):
    vals = []
    for name, fn in Descriptors.descList:
        try:
            vals.append(fn(mol))
        except Exception:
            vals.append(float('nan'))
    return np.array(vals, dtype=float)

def mol_morgan(mol):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, RADIUS, nBits=N_BITS)
    arr = np.zeros((N_BITS,), dtype=float)
    for i in range(N_BITS):
        arr[i] = fp[i]
    return arr

def main():
    rows = list(csv.DictReader(open('data/holdout_literature_extracted.csv')))
    kept_idx = [i for i, r in enumerate(rows) if r['Smiles'] and 'Cytop' not in r['Name']]

    names = []
    desc_matrix = []
    fing_matrix = []
    n_components_list = []
    failed = []

    for i in kept_idx:
        r = rows[i]
        comps = get_components(r['Smiles'])
        desc_acc = np.zeros(len(DESC_NAMES))
        fing_acc = np.zeros(N_BITS)
        ok = True
        for w, smi in comps:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                ok = False
                break
            desc_acc += w * mol_descriptors(mol)
            fing_acc += w * mol_morgan(mol)
        if not ok:
            failed.append(r['Name'])
            continue
        names.append(r['Name'])
        desc_matrix.append(desc_acc)
        fing_matrix.append(fing_acc)
        n_components_list.append(len(comps))

    print('rows featurized:', len(names), 'failed:', failed)

    with open('data/holdout_desc.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Name', 'n_components'] + DESC_NAMES)
        for name, nc, vec in zip(names, n_components_list, desc_matrix):
            w.writerow([name, nc] + list(vec))

    with open('data/holdout_fing.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Name', 'n_components'] + [f'bit_{i}' for i in range(N_BITS)])
        for name, nc, vec in zip(names, n_components_list, fing_matrix):
            w.writerow([name, nc] + list(vec))

    print('wrote data/holdout_desc.csv and data/holdout_fing.csv')

if __name__ == '__main__':
    main()
