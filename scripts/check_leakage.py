import sys, csv
sys.path.insert(0, 'scripts')
from parse_multicomp import parse_entry
import pandas as pd
from rdkit import Chem

def canon(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return Chem.MolToSmiles(m)

def get_components(s):
    if '|' in s or any(k in s for k in ['COPOLYMER','BLEND','GRAFT','PRECURSOR']):
        return parse_entry(s)
    return [(1.0, s)]

def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    holdout = pd.read_csv('data/holdout_literature_extracted.csv')
    holdout = holdout[~holdout['Name'].str.contains('Cytop', na=False)].reset_index(drop=True)

    train_canon = set()
    for smi in trainA['Smiles']:
        c = canon(smi)
        if c:
            train_canon.add(c)

    statuses = []
    for i, row in holdout.iterrows():
        comps = get_components(row['Smiles'])
        matches = []
        for w, smi in comps:
            c = canon(smi)
            matches.append(c is not None and c in train_canon)
        if all(matches):
            statuses.append('fully_duplicate')
        elif any(matches):
            statuses.append('partial_duplicate')
        else:
            statuses.append('novel')

    holdout['DuplicateStatus'] = statuses
    holdout.to_csv('data/holdout_literature_extracted_with_dupstatus.csv', index=False)
    print(holdout['DuplicateStatus'].value_counts())
    print('wrote data/holdout_literature_extracted_with_dupstatus.csv')

if __name__ == '__main__':
    main()
