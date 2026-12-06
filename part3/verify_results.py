"""Independent structural and model-provenance checks of a completed experiment."""
from pathlib import Path
import argparse,json,struct,math,hashlib
from run_online import check_csv,valid_model,sha
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));a=p.parse_args();r=ROOT/a.results
    m=json.loads((r/'experiment.json').read_text());total=0;phases=0
    for seed in m['seeds']:
        assert check_csv(r/f'initial_seed{seed}_initial.csv',m['evaluation'],True)[0] is not None
        total+=m['evaluation'];phases+=1
        for name,g,n,warm in m['conditions']:
            model=r/f'{name}_seed{seed}.nn';assert valid_model(model)
            receipt=json.loads((r/f'{name}_seed{seed}_complete.json').read_text());assert receipt['evaluation_complete'] and receipt['trained_sha256']==sha(model)
            for phase,count in [('train',m['rounds']),('eval',m['evaluation'])]:
                assert check_csv(r/f'{name}_seed{seed}_{phase}.csv',count,phase=='eval')[0] is not None
                total+=count;phases+=1
    validations=[json.loads(p.read_text()) for p in (r/'diagnostics').rglob('validation.json')]
    result=dict(valid=True,analyzed_rounds=total,completed_phases=phases,archived_attempts=len(validations),archived_failed_attempts=sum(not x['valid'] for x in validations),pretrained_sha256=sha(ROOT/'models/pretrained.nn'))
    (r/'VALIDATION.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
