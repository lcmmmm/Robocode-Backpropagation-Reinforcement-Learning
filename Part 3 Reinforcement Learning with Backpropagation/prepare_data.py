"""Export the user's Part 2 baseline seed-0 LUT; split by state, not individual row."""
from pathlib import Path
import csv, struct, json, random, hashlib
ROOT=Path(__file__).resolve().parent

def state_features(own,enemy,distance,bearing,wall):
    import math
    unit=lambda x:2*max(0,min(1,x))-1
    e=[15,50,85];d=[100,300,600]
    return [unit(e[own]/150),unit(e[enemy]/150),unit(d[distance]/1000),
            math.sin(bearing*math.pi/2),math.cos(bearing*math.pi/2),unit((40 if wall else 190)/300)]

def main():
    lut=ROOT/'data/part2_luts/q_dense_e01_seed0.lut';raw=lut.read_bytes()
    assert len(raw)==15560 and struct.unpack('>ii',raw[:8])==(0x4c555432,1296)
    entries=[]
    for idx,(q,visits) in enumerate(struct.iter_unpack('>di',raw[8:])):
        n=idx;bins=[]
        for b in [6,2,4,3,3,3]:bins.append(n%b);n//=b
        own,enemy,distance,bearing,wall,action=bins[::-1]
        entries.append((idx//6,state_features(own,enemy,distance,bearing,wall)+[int(i==action) for i in range(6)],q,visits))
    states=sorted({s for s,x,q,v in entries if v>0});random.Random(42).shuffle(states)
    n=len(states);splits={s:('train' if i<int(.7*n) else 'val' if i<int(.85*n) else 'test') for i,s in enumerate(states)}
    target=ROOT/'data/lut_supervised.csv'
    with target.open('w',newline='') as f:
        w=csv.writer(f);w.writerow([f'x{i}' for i in range(12)]+['q','split','state','visits'])
        for s,x,q,v in entries:
            if v>0:w.writerow(x+[q,splits[s],s,v])
    counts={k:sum(v>0 and splits[s]==k for s,x,q,v in entries) for k in ['train','val','test']}
    meta=dict(source=lut.name,sha256=hashlib.sha256(raw).hexdigest(),all_entries=1296,
        visited_entries=sum(v>0 for s,x,q,v in entries),visited_states=n,split_rows=counts,
        state_split_seed=42,energy_centres=[15,50,85],distance_centres=[100,300,600],
        wall_centres={'near':40,'far':190},q_scale=20,
        note='Unvisited Q=0 entries are unknown estimates, excluded from supervised targets; bin centres reconstruct representative states only.')
    (ROOT/'data/dataset.json').write_text(json.dumps(meta,indent=2));print(meta)
if __name__=='__main__':main()
