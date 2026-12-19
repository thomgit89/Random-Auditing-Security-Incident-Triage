import hashlib
import json
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,default=str),encoding='utf8')

def load_config(path):
    data=json.loads(Path(path).read_text(encoding='utf8'))
    assert data['scenario']=='observed_chronology_only'
    assert data['review_fraction']>0 and data['review_fraction']<1
    assert 0<data['audit_fraction_of_review']<1
    assert len(data['seeds'])>=2
    assert set(data['label_mapping'].values())=={0,1}
    assert len(data['retained_exploratory_comparisons'])==2
    assert len(set(a['name'] for a in data['arms']))==len(data['arms'])
    return data
