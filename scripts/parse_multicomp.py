import re

KEYWORDS = ['PRECURSOR BLEND', 'COPOLYMER', 'BLEND', 'GRAFT', 'PRECURSOR']

def strip_leading_keyword(s):
    s = s.strip()
    for kw in KEYWORDS:
        if s.upper().startswith(kw):
            s = s[len(kw):].strip()
            # strip a leading parenthetical note e.g. "(crosslinked network)"
            m = re.match(r'^\([^)]*\)\s*(.*)$', s)
            if m:
                s = m.group(1).strip()
            return s
    return s

def parse_entry(full_smiles):
    """Return list of (weight_or_None, smiles) tuples."""
    s = strip_leading_keyword(full_smiles)
    segments = [seg.strip() for seg in s.split('|')]
    out = []
    for seg in segments:
        if ':' not in seg:
            out.append((None, seg))
            continue
        label, smi = seg.rsplit(':', 1)
        smi = smi.strip()
        wmatch = re.search(r'(\d+(?:\.\d+)?)\s*%', label)
        if wmatch:
            weight = float(wmatch.group(1)) / 100.0
        else:
            wmatch2 = re.search(r'(\d+(?:\.\d+)?)\s*parts?', label, re.IGNORECASE)
            weight = float(wmatch2.group(1)) if wmatch2 else None
        out.append((weight, smi))
    # normalize weights
    weights = [w for w, _ in out]
    if all(w is not None for w in weights):
        total = sum(weights)
        out = [(w/total, smi) for w, smi in out]
    else:
        n = len(out)
        out = [(1.0/n, smi) for _, smi in out]
    return out

if __name__ == '__main__':
    import csv
    rows = list(csv.DictReader(open('data/holdout_literature_extracted.csv')))
    rows = [r for r in rows if r['Smiles'] and 'Cytop' not in r['Name']]
    for r in rows:
        s = r['Smiles']
        if '|' in s or any(k in s for k in ['COPOLYMER','BLEND','GRAFT','PRECURSOR']):
            parsed = parse_entry(s)
            total_w = sum(w for w,_ in parsed)
            if abs(total_w - 1.0) > 1e-6:
                print('WEIGHT SUM ERROR', r['Name'], total_w)
            for w, smi in parsed:
                if not smi or smi[0] not in '*[A-Za-z' and not smi[0].isalpha():
                    print('SUSPECT SMILES', r['Name'], repr(smi))
    print('parser self-check done')
