"""Run the frozen upper equality panel with local Ollama. Python 3.10+."""
import json, hashlib, os, sys, zipfile, subprocess
from pathlib import Path
from collections import Counter
from itertools import product
import run

os.chdir(Path(__file__).resolve().parent)
data=Path('panel.jsonl').read_bytes()
digest=hashlib.sha256(data).hexdigest()
if digest!='0a2aa6b89ee07c128f0a356330d9734ed18ff7df1e4012148bf680fb37e19580':
    raise ValueError("Panel changed")
cases=list(map(json.loads,data.splitlines()))
keys=Counter((c['family_id'], c['style'],c['form'],c['mapping']) for c in cases)
ids=set(c['family_id'] for c in cases)
if len(ids)!=60 or keys!=Counter(product(ids,['source','simplified'],['negated','direct'],['ab','ba'])):
    raise ValueError("Incomplete pairing")
if any(c['direction']!='le' or c['offset'] or c['expected']!=c['mapping'][0].upper() for c in cases):
    raise ValueError("Unexpected condition")
print("Verified 60 documents x 8 prompts =",len(cases),flush=True)
if sys.argv[1:]==['--check']:
    sys.exit(0)
out=Path('outputs')
out.mkdir(exist_ok=True)
files=[]
versions=set()
for size in ('4b','9b'):
    name='qwen3.5:'+size+'-q4_K_M'
    entry=run.model_details(name)
    if entry['details']['quantization_level'].upper()!='Q4_K_M' or 'thinking' not in entry['capabilities']:
        raise ValueError('Check model quantization and thinking support: '+name)
    versions.add(entry['runtime_version'])
    if len(versions)!=1:
        raise ValueError('Runtime changed')
    entry.update(num_ctx=2048,generation_timeout=300)
    path=out/(size+'.jsonl')
    meta=out/(size+'.json')
    show=run.ollama('/api/show',{'model':name})
    if path.exists():
        previous=json.loads(meta.read_text())
        if previous['digest']!=entry['digest'] or previous['runtime_version']!=entry['runtime_version']:
            raise ValueError('Resume identity changed')
    def capture():
        loaded=[m for m in run.ollama('/api/ps')['models'] if m['digest']==entry['digest']]
        if len(loaded)!=1 or not loaded[0].get('size_vram'):
            raise RuntimeError('No GPU allocation. Check ollama ps and nvidia-smi.')
        record={k:entry[k] for k in ('name','digest','runtime_version','details','capabilities')}
        record.update(suite_sha256=digest,think=False,num_ctx=2048,num_predict=8,seed=42,temperature=0,
            size_vram=loaded[0]['size_vram'],template=show.get('template'),parameters=show.get('parameters'),
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True))
        meta.write_text(json.dumps(record,ensure_ascii=False,indent=2))
    try:
        if not path.exists() or not path.stat().st_size:
            run.ollama('/api/generate',{'model':name,'stream':False,'keep_alive':'20m','options':{'num_ctx':2048}},timeout=300)
            capture()
        run.evaluate(cases,entry,path,digest)
        if run.model_details(name)['digest']!=entry['digest']:
            raise ValueError('Model changed')
        rows=list(map(json.loads,path.read_bytes().splitlines()))
        if len(rows)!=480: raise ValueError('Incomplete predictions')
        for row in rows:
            match=run.LABEL_PATTERN.fullmatch(row['raw_prediction'].strip())
            if row['prediction']!=(match.group(1).upper() if match else ''):
                raise ValueError('Prediction mismatch')
        print(name,'invalid',sum(not r['prediction'] for r in rows))
        files.extend([path,meta])
    finally:
        run.ollama('/api/generate',{'model':name,'keep_alive':0},timeout=120)
with zipfile.ZipFile('qwen-results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in files: z.write(f,f.name)
print('Complete: qwen-results.zip')
