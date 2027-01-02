"""The first-party accounts remain CSV. Additional ablation ledgers are newly written as gzip CSV."""
from pathlib import Path
import gzip
def ledger(p):
 p=Path(p)
 if p.exists():return p
 return p.with_name(p.name+'.gz')
def openbook(p):
 candidate=ledger(p)
 if candidate.suffix=='.gz':return gzip.open(candidate,'rt',encoding='utf-8-sig',newline='')
 return candidate.open(encoding='utf-8-sig',newline='')
def new_compressed_ledger(frame,base):
 file=base.with_suffix('.csv.gz');tmp=base.with_suffix('.partial.csv.gz')
 assert not base.with_suffix('.csv').exists()
 tmp.write_bytes(gzip.compress(frame.to_csv(index=False).encode('utf-8-sig'),compresslevel=4,mtime=0))
 tmp.replace(file)
