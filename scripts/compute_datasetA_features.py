import csv
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
import numpy as np

DESC_NAMES = [name for name, _ in Descriptors.descList]
N_BITS = 2048
RADIUS = 2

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
    rows = list(csv.DictReader(open('data/barnett_datasetA_imputed_all.csv')))
    names = []
    desc_matrix = []
    fing_matrix = []
    failed = []
    for r in rows:
        smi = r['Smiles']
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            failed.append(r['Name'])
            desc_matrix.append(np.full(len(DESC_NAMES), np.nan))
            fing_matrix.append(np.zeros(N_BITS))
            names.append(r['Name'])
            continue
        names.append(r['Name'])
        desc_matrix.append(mol_descriptors(mol))
        fing_matrix.append(mol_morgan(mol))

    print('Dataset A rows featurized:', len(names), 'failed:', failed)

    with open('data/datasetA_desc_recomputed.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Name'] + DESC_NAMES)
        for name, vec in zip(names, desc_matrix):
            w.writerow([name] + list(vec))

    with open('data/datasetA_fing_recomputed.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Name'] + [f'bit_{i}' for i in range(N_BITS)])
        for name, vec in zip(names, fing_matrix):
            w.writerow([name] + list(vec))

    print('wrote data/datasetA_desc_recomputed.csv and data/datasetA_fing_recomputed.csv')

if __name__ == '__main__':
    main()
