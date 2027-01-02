"""Record the exact primary score, accounts and shipped checkpoints before the extension."""
from energy import *
from datetime import datetime, timezone
import shutil
def freeze():
    base=OUT/'weights'
    base.mkdir(exist_ok=True)
    models={}
    for src in SRCS:
        for sd in SEEDS:
            path=gatefile('year',src,'full',sd,4)
            f=base/path.name
            if not f.exists():shutil.copyfile(path,f)
            net=get_gate(f,'full')
            meta=json.loads(path.with_suffix('.json').read_text())[-1]
            assert meta['max_exit']<='2025-06-27' and meta['hash']==statehash(net)
            assert statehash(get_gate(path,'full'))==meta['hash']
            models[f.name]=dict(alpha=net.alpha().item(),sha256=sha(f),state=meta['hash'],last_exit=meta['max_exit'])
    assert len(models)==15
    files='bridge.py books.py replay.cpp network.py wavebank.py router.py routetest.py matched.py chrono.py coherence.py reliability.py dual.py energy.py energy_protocol.md PROTOCOL.md'.split()
    meta=(OUT/'primary_lock.json')
    utc=json.loads(meta.read_text(encoding='utf8'))['utc'] if meta.exists() else datetime.now(timezone.utc).isoformat()
    lock('primary_lock',dict(utc=utc,selection='year and earlier, exploratory',extension='2026-07-01 to 2026-12-16, carry positions from the main year, no refit',
        score='energy.main_score',variant='strong / main',step=5,epoch=4,bands=16,d=[1,120],memory=96,energy=2.,neural=.5,
        risk='response + 0.5*act',policy='flat',target=1.,bp=12.,gamma=.018,curvature=.010,smoothing=.003,
        seeds=SEEDS,directions=DIRS,minimum_direction_wins=9,include_every_market=True,
        compare='text33 and maximum over 49x3, AR and SR compared separately. Also show wins at +5pp and +0.5 SR.',
        ablations='uniform, fixed_energy, energy_only, neural_only, fixed_age, instant, local, noaux, raw20, rawlag, zero, E, main under original, unit, tilt',
        code={f:sha(ROOT/f) for f in files},weights=models,source=sha(OUT/'source_checks.csv'),ref=sha(RD/'closing_table.csv')))
    log('frozen',len(models),utc,sha(meta))
def check():
    x=json.loads((OUT/'primary_lock.json').read_text(encoding='utf8'))
    assert all(sha(ROOT/k)==v for k,v in x['code'].items())
    assert all(sha(OUT/'weights'/k)==v['sha256'] for k,v in x['weights'].items())
    assert x['ref']==sha(RD/'closing_table.csv') and x['source']==sha(OUT/'source_checks.csv')
    return x
def frozen_gate(src,sd):
    return get_gate(OUT/'weights'/gatefile('year',src,'full',sd,4).name,'full')
if __name__=='__main__':
    freeze();check()
