"""Verify the distributed data and trained-state inventory."""
from pathlib import Path
import argparse,hashlib,json
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');p.add_argument('--full',action='store_true',help='Hash data arrays as well as checkpoint/config files.');a=p.parse_args()
folders=['data','Process_data','comparison_models','Experiments','checkpoints','Abalation','Results','A4_replication/checkpoints','configs']
def digest(f):
 h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
path=R/'artifact_manifest.json'
if a.write:
 result={}
 for d in folders:
  for f in sorted((R/d).rglob('*')):
   if f.is_file() and f.suffix in ['.npy','.npz','.h5','.pth','.pt','.pkl','.json']:
    data=str(f.relative_to(R)).startswith(('data/','Process_data/'))
    result[str(f.relative_to(R))]={'bytes':f.stat().st_size,'sha256':digest(f),'data':data}
 path.write_text(json.dumps(result,indent=2));print('Wrote',len(result),'artifact records')
else:
 ref=json.loads(path.read_text());errors=[]
 for name,info in ref.items():
  f=R/name
  if not f.exists() or f.stat().st_size!=info['bytes']:errors.append(name+': missing or incorrect size');continue
  if (a.full or not info['data']) and digest(f)!=info['sha256']:errors.append(name+': hash mismatch')
 if errors:raise SystemExit('\n'.join(errors))
 print('Verified',len(ref),'artifact records', '(data hashes included)' if a.full else '(data sizes checked; --full also hashes data)')
