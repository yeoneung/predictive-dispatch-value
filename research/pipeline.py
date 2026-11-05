"""Bounded, restartable research matrix; two independent site groups share no outputs."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=['opsd','uci'],required=True)
    a=p.parse_args()
    sites='industrial1,industrial3' if a.group=='opsd' else 'uci_MT_066,uci_MT_239,uci_MT_259,uci_MT_297,uci_MT_320'
    for phase in ['sensitivity','fine','causal','unmatched']:
        command=[sys.executable,'-X','utf8','run.py','--sites',sites,'--phase',phase,'--with-stochastic']
        subprocess.run(command,cwd=HERE,check=True)
        print('PHASE COMPLETE',a.group,phase,flush=True)

if __name__=='__main__':
    main()
