"""Verify the frozen full recomputation manifest plus the later held-out experiment and page."""
from verify_round import *
if __name__=='__main__':
    assert __debug__
    log=root/'checkpoints/theory-full.json';frozen=json.loads(log.read_text(encoding='utf8'))
    assert len(frozen['tests'])==15 and all(x['exit']==0 for x in frozen['tests'])
    changed=[p for p,h in frozen['sha256'].items() if digest(root/p)!=h];assert not changed,changed
    assert sum(frozen['rows'].values())==5279
    hold=D/'holdout.csv';html=root/'理论策略对照.html';a,b=digest(hold),digest(html)
    run('theory/holdout.py');run('scripts/theory_view.py');assert digest(hold)==a and digest(html)==b
    r=read('holdout');assert len(r)==144
    for name,i,j in [('linked_iid',16,0),('stable',16,0),('markov',16,16),('linked_return',16,16),('weak_return',16,4),('late_return',16,16),('iid',0,0)]:
        vals=[x for x in r if x['scenario']==name];assert len(vals)==16 and sum(bool(z['old_first'])for z in vals)==i and sum(bool(z['paired_first'])for z in vals)==j
    docs=[next(root.glob(n+'-*.md')) for n in ['00','30','99']];count=0
    for doc in docs:
        for ref in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf8')):
            if ref.startswith(('http:', 'https:', '#')):continue
            assert (root/unquote(ref.split('#')[0])).is_file(),ref;count+=1
    for ref in re.findall('href="([^"]+)"',html.read_text(encoding='utf8')):assert (root/ref).is_file(),ref
    report=dict(full_manifest=digest(log),tests=tests,extra_links=count,extra_rows=len(r),files={p.relative_to(root).as_posix():digest(p)for p in docs+[html,hold,D/'holdout.py',D/'final_check.py',root/'scripts/theory_view.py']})
    (root/'checkpoints/theory-final.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print('OK 15 prior checks,',len(frozen['sha256']),'hashes unchanged, 5279 + 144 rows,',count,'additional links, page and holdout identically reproduced')
