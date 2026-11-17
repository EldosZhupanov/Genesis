"""Download/verify reviewed pure-Python wheels, without installing or importing.

Uses the frozen intake URLs/hashes, validates wheel RECORD, rejects .pth/binaries
and path traversal. Does not modify the virtual environment or resolve new deps.
"""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import urllib.request
import zipfile


def prepare(destination:Path,manifest:Path):
    destination.mkdir(parents=True,exist_ok=True)
    packages=json.loads(manifest.read_text())
    if set(packages)!={'fla-core','einops'}:raise ValueError('Unexpected dependency set')
    for name,item in packages.items():
        filename=Path(item['local_wheel']).name
        path=destination/filename
        if not path.exists():
            data=urllib.request.urlopen(item['url'],timeout=30).read()
            if hashlib.sha256(data).hexdigest()!=item['sha256']:raise ValueError('Wheel hash mismatch')
            path.write_bytes(data)
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=item['sha256']:raise ValueError('Wheel changed')
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for entry in z.namelist():
                if PurePosixPath(entry).is_absolute() or '..' in PurePosixPath(entry).parts:
                    raise ValueError('Unsafe wheel path')
                if entry.endswith(('.pth','.so','.dll','.exe')):raise ValueError('Unexpected executable payload')
            record=next(n for n in z.namelist() if n.endswith('.dist-info/RECORD'))
            for filename,digest,size in csv.reader(io.StringIO(z.read(record).decode())):
                if digest:
                    algorithm,encoded=digest.split('=',1)
                    if algorithm!='sha256':raise ValueError('Unexpected RECORD hash')
                    actual=base64.urlsafe_b64encode(hashlib.sha256(z.read(filename)).digest()).decode().rstrip('=')
                    if actual!=encoded:raise ValueError('RECORD mismatch')
            target=destination/name
            if not target.exists():z.extractall(target)
            for entry in z.namelist():
                if not entry.endswith('/') and (target/entry).read_bytes()!=z.read(entry):
                    raise ValueError('Extracted package differs from verified wheel')
    return packages


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('experiments/FOUNDATION-ENGINEERING-001/DEPENDENCIES_INTAKE.json'))
    a=p.parse_args();result=prepare(a.destination,a.manifest)
    print(json.dumps({k:{'version':v['version'],'sha256':v['sha256']} for k,v in result.items()},indent=2))
