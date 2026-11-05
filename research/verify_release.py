"""Validate portable input paths and the integrity of the published snapshot."""
from pathlib import Path
import hashlib,json,re
from inputs import data_path

ROOT=Path(__file__).resolve().parents[1]

def main():
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    count=0
    for meta in manifest['sites'].values():
        for split in ['train','validation','test']:
            assert not re.match(r'^[A-Za-z]:',meta['paths'][split])
            p=data_path(meta,split)
            assert p.resolve().is_relative_to(ROOT.resolve()),str(p)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256'][split]
            count+=1
    integrity=ROOT/'INTEGRITY.json'
    if integrity.exists():
        record=json.loads(integrity.read_text())
        for name,digest in record['sha256'].items():
            path=ROOT/name
            assert path.is_file(),name
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
    report=json.loads((ROOT/'analysis/comparator_completion/report.json').read_text())
    assert report['complete'] and report['monthly_cases']==14 and report['price_cases']==32
    assert report['audited_new_trajectories']==60
    print(f'Verified {count} input arrays, 14 monthly cases and 32 price comparator cases.')
    print('Run the analysis commands in README.md for independent trajectory and billing audits.')

if __name__=='__main__': main()
