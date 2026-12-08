"""Restore the versioned datasets and checkpoints distributed with this release."""
from pathlib import Path
import hashlib,json,shutil,subprocess,tempfile,urllib.request
ROOT=Path(__file__).resolve().parent
class AssetStream:
 def __init__(self,paths):self.paths=iter(paths);self.current=None
 def read(self,n):
  data=bytearray()
  while len(data)<n:
   if self.current is None:
    try:self.current=next(self.paths).open('rb')
    except StopIteration:break
   piece=self.current.read(n-len(data))
   if piece:data.extend(piece)
   else:self.current.close();self.current=None
  return bytes(data)
 def close(self):
  if self.current is not None:self.current.close()
def ensure_artifacts(root=ROOT):
 root=Path(root);info=json.loads((root/'release_artifacts.json').read_text())
 missing=[f for f in info['files'] if not (root/f['path']).is_file() or (root/f['path']).stat().st_size!=f['bytes']]
 if not missing:return
 print('Downloading datasets and checkpoints for '+info['repository'],flush=True)
 import tarfile
 with tempfile.TemporaryDirectory(prefix='forecast-artifacts-') as tmp:
  tmp=Path(tmp);parts=[]
  for asset in info['assets']:
   destination=tmp/asset['name']
   if shutil.which('gh'):
    subprocess.run(['gh','release','download',info['tag'],'--repo',info['repository'],'--pattern',asset['name'],'--dir',str(tmp)],check=True)
   else:
    url='https://github.com/'+info['repository']+'/releases/download/'+info['tag']+'/'+asset['name']
    try:urllib.request.urlretrieve(url,destination)
    except Exception as exc:raise RuntimeError('Install GitHub CLI and run gh auth login for access to private release artifacts.') from exc
   h=hashlib.sha256()
   with destination.open('rb') as s:
    for b in iter(lambda:s.read(8*1024*1024),b''):h.update(b)
   if destination.stat().st_size!=asset['bytes'] or h.hexdigest()!=asset['sha256']:raise ValueError('Release artifact checksum failed: '+asset['name'])
   parts.append(destination)
  stream=AssetStream(parts)
  try:
   with tarfile.open(fileobj=stream,mode='r|gz') as archive:
    for member in archive:
     rel=Path(member.name)
     if rel.is_absolute() or '..' in rel.parts or not (member.isfile() or member.islnk()):raise ValueError('Invalid archive entry: '+member.name)
     out=root/rel
     if out.is_file() and (member.islnk() or out.stat().st_size==member.size):continue
     out.parent.mkdir(parents=True,exist_ok=True)
     if member.islnk():
      link=Path(member.linkname)
      if link.is_absolute() or '..' in link.parts:raise ValueError('Invalid archive link')
      shutil.copyfile(root/link,out)
     else:
      with archive.extractfile(member) as source,out.with_name(out.name+'.download').open('wb') as target:shutil.copyfileobj(source,target,1024*1024)
      out.with_name(out.name+'.download').replace(out)
  finally:stream.close()
  for f in info['files']:
   path=root/f['path']
   if not path.is_file() or path.stat().st_size!=f['bytes']:raise ValueError('Incomplete artifact extraction: '+f['path'])
 print('Datasets and checkpoints restored.',flush=True)
if __name__=='__main__':ensure_artifacts()
