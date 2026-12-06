"""Real Robocode experiments with atomic output publication, retries and resume.
Use --output smoke for short tests so the full result directory is untouched.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math,os,shutil,struct,subprocess,time
ROOT=Path(__file__).resolve().parent
FLAGS=['-Xmx384m','-Djava.security.manager=allow','-Dsun.reflect.noInflation=true',
       '--add-opens=java.base/java.lang=ALL-UNNAMED','--add-opens=java.base/java.lang.reflect=ALL-UNNAMED',
       '--add-opens=java.base/sun.net.www.protocol.jar=ALL-UNNAMED']
CONDITIONS=[('warm_g095_n1',.95,1,True),('cold_g095_n1',.95,1,False),
 ('warm_g0_n1',0,1,True),('warm_g05_n1',.5,1,True),('warm_g09_n1',.9,1,True),
 ('warm_g099_n1',.99,1,True),('warm_g095_n4',.95,4,True),
 ('warm_g095_n16',.95,16,True),('warm_g095_n32',.95,32,True)]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def check_csv(path,n,evaluation):
    try:
        with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        ids=[int(r['round']) for r in rows]
        if ids!=list(range(1,n+1)):
            return None,f'rows={len(rows)}/{n}, missing={sorted(set(range(1,n+1))-set(ids))[:20]}'
        for r in rows:
            if r['outcome'] not in ['0','1'] or not all(math.isfinite(float(v)) for v in r.values()):return None,'Invalid row'
            if evaluation and float(r['updates'])!=0:return None,'Frozen evaluation updated weights'
        return rows,'OK'
    except (OSError,ValueError,KeyError,TypeError) as e:return None,str(e)

def valid_model(path):
    try:
        b=path.read_bytes();magic,inputs,hidden,lr,mom,scale,size=struct.unpack('>iiidddi',b[:40])
        return magic==0x4e4e5133 and inputs==12 and 0<hidden<=1024 and size==hidden*14+1 and len(b)==40+16*size and scale==20 and lr>0 and 0<=mom<1 and all(math.isfinite(v[0]) for v in struct.iter_unpack('>d',b[40:]))
    except (OSError,struct.error):return False

def atomic_copy(src,dst):
    tmp=Path(str(dst)+'.tmp');shutil.copy2(src,tmp);tmp.replace(dst)

def create_home(source,home):
    if home.exists():shutil.rmtree(home)
    home.mkdir(parents=True)
    shutil.copytree(source/'libs',home/'libs')
    sample=home/'robots/sample';sample.mkdir(parents=True)
    for p in (source/'robots/sample').glob('SpinBot*'):shutil.copy2(p,sample/p.name)
    compiled=ROOT/'sample_classes/sample/SpinBot.class'
    if compiled.exists():shutil.copy2(compiled,sample/'SpinBot.class')
    shutil.copytree(ROOT/'classes/nnrobot',home/'robots/nnrobot')
    data=home/'robots/nnrobot/NeuralTank.data';data.mkdir()
    return data

def run_phase(args,home,data,prefix,seed,condition,phase,initial,selected):
    name,gamma,replay,warm=condition;n=args.rounds if phase=='train' else args.evaluation
    if phase=='initial':n=args.evaluation
    for attempt in range(1,args.attempts+1):
        stamp=str(time.time_ns());diag=args.output/'diagnostics'/f'{prefix.name}_{phase}_{stamp}'
        diag.mkdir(parents=True)
        for f in ['metrics.csv','trained.nn','initial.nn','config.properties']:(data/f).unlink(missing_ok=True)
        if initial:shutil.copy2(initial,data/'initial.nn')
        config=dict(seed=seed if phase=='train' else 10000+seed,epsilon=.1 if phase=='train' else 0,
                    gamma=gamma,replay=replay,intermediate='true',learning=str(phase=='train').lower(),
                    initial='initial.nn' if initial else 'none',hidden=int(selected['hidden']),
                    rate=selected['lr'],momentum=selected['momentum'])
        (data/'config.properties').write_text(''.join(f'{k}={v}\n' for k,v in config.items()),encoding='ascii')
        shutil.copy2(data/'config.properties',diag/'config.properties')
        (home/'robots/robot.database').unlink(missing_ok=True)
        cp=str(home/'libs/robocode.jar')+os.pathsep+str(ROOT/'runner')
        cmd=['java']+FLAGS+['-cp',cp,'RunBattle',str(home),str(n),str(config['seed'])]
        start=time.monotonic()
        with (diag/'engine.log').open('w',encoding='utf-8') as f:
            result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=home,timeout=1800)
        for f in ['metrics.csv','trained.nn']:
            if (data/f).exists():shutil.copy2(data/f,diag/f)
        rows,reason=check_csv(diag/'metrics.csv',n,phase!='train')
        if result.returncode:rows=None;reason=f'Engine exit {result.returncode}'
        if not valid_model(diag/'trained.nn'):rows=None;reason='Invalid saved weights'
        if phase!='train' and initial and valid_model(diag/'trained.nn') and (diag/'trained.nn').read_bytes()!=Path(initial).read_bytes():rows=None;reason='Evaluation changed weights'
        log=(diag/'engine.log').read_text(errors='replace')
        if any(t in log for t in ['Exception','Preventing','Nonfinite']):rows=None;reason='Engine/robot error in log'
        (diag/'validation.json').write_text(json.dumps(dict(valid=rows is not None,reason=reason,attempt=attempt,seconds=time.monotonic()-start),indent=2))
        if rows is not None:
            atomic_copy(diag/'metrics.csv',Path(str(prefix)+f'_{phase}.csv'))
            atomic_copy(diag/'engine.log',Path(str(prefix)+f'_{phase}.log'))
            if phase=='train':atomic_copy(diag/'trained.nn',Path(str(prefix)+'.nn'))
            print(f'{name} seed={seed} {phase}: {sum(int(r["outcome"]) for r in rows)}/{n} ({time.monotonic()-start:.1f}s)',flush=True)
            return
        print(f'RETRY {name} seed={seed} {phase}: {reason}; evidence: {diag}',flush=True)
    raise RuntimeError(f'Incomplete {name} seed {seed} {phase}; no rows were fabricated. Resume with the same command.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--home',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=600);p.add_argument('--evaluation',type=int,default=200)
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--attempts',type=int,default=3)
    p.add_argument('--output',type=Path,default=Path('results'))
    args=p.parse_args();args.home=args.home.resolve();args.output=(ROOT/args.output).resolve()
    if min(args.rounds,args.evaluation,args.seeds,args.attempts)<1:p.error('Counts must be positive')
    model=ROOT/'models/pretrained.nn'
    if not valid_model(model):p.error('Run offline training first; models/pretrained.nn is absent or invalid')
    if not (ROOT/'runner/RunBattle.class').exists():p.error('Run build.py first')
    selected=next(csv.DictReader((ROOT/'offline/selected.csv').open()))
    args.output.mkdir(parents=True,exist_ok=True)
    settings=dict(engine='Classic Robocode 1.9.5.6',opponent='sample.SpinBot',battlefield=[800,600],
        rounds=args.rounds,evaluation=args.evaluation,seeds=list(range(args.seeds)),
        conditions=CONDITIONS,pretrained_sha256=sha(model),selected=selected,
        epsilon_train=.1,epsilon_eval=0,alpha=.1,macro_ticks=16)
    serialized=json.loads(json.dumps(settings));manifest=args.output/'experiment.json'
    if manifest.exists() and json.loads(manifest.read_text())!=serialized:p.error('Output belongs to different settings; choose a different --output')
    manifest.write_text(json.dumps(settings,indent=2))
    work=ROOT/'work'/args.output.name
    for seed in range(args.seeds):
        home=(work/f'seed{seed}').resolve();data=None
        frozen=args.output/f'initial_seed{seed}'
        if check_csv(Path(str(frozen)+'_initial.csv'),args.evaluation,True)[0] is None:
            data=create_home(args.home,home)
            run_phase(args,home,data,frozen,seed,('frozen_pretrained',.95,1,True),'initial',model,selected)
        for condition in CONDITIONS:
            name,gamma,replay,warm=condition;prefix=args.output/f'{name}_seed{seed}'
            train=Path(str(prefix)+'_train.csv');ev=Path(str(prefix)+'_eval.csv');weights=Path(str(prefix)+'.nn')
            receipt=Path(str(prefix)+'_complete.json')
            good_train=check_csv(train,args.rounds,False)[0] is not None and valid_model(weights)
            marker=json.loads(receipt.read_text()) if receipt.exists() else {}
            good_eval=good_train and check_csv(ev,args.evaluation,True)[0] is not None and marker.get('trained_sha256')==sha(weights) and marker.get('evaluation_complete') is True
            if good_eval:print(f'SKIP {name} seed={seed}',flush=True);continue
            if data is None:data=create_home(args.home,home)
            if not good_train:
                receipt.write_text(json.dumps(dict(evaluation_complete=False)))
                run_phase(args,home,data,prefix,seed,condition,'train',model if warm else None,selected)
            receipt.write_text(json.dumps(dict(evaluation_complete=False,trained_sha256=sha(weights))))
            run_phase(args,home,data,prefix,seed,condition,'eval',weights,selected)
            receipt.write_text(json.dumps(dict(evaluation_complete=True,trained_sha256=sha(weights))))
    print('DONE: complete, validated actual Robocode results in '+str(args.output),flush=True)
if __name__=='__main__':main()
