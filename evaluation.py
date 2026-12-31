"""Model-independent multilingual ASR evaluation; no inference or retraining."""
import csv, math, hashlib, unicodedata
from collections import defaultdict, Counter
from pathlib import Path

def normalize(text):
    return ' '.join(unicodedata.normalize('NFC',text).split())

def edit_counts(ref,hyp):
    """Levenshtein counts (substitution, deletion, insertion), deterministic ties.
    Equal-cost alignments can differ; choose diagonal, deletion, insertion.
    """
    prev=[(j,0,0,j) for j in range(len(hyp)+1)]
    for i,a in enumerate(ref,1):
        curr=[(i,0,i,0)]
        for j,b in enumerate(hyp,1):
            c,s,d,k=prev[j-1]
            diag=(c+int(a!=b),s+int(a!=b),d,k)
            c,s,d,k=prev[j]
            delete=(c+1,s,d+1,k)
            c,s,d,k=curr[-1]
            insert=(c+1,s,d,k+1)
            curr.append(min((diag,delete,insert),key=lambda x:x[0]))
        prev=curr
    return prev[-1][1:]

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        return list(r),set(r.fieldnames or [])

def load_predictions(path,manifest=None):
    rows,fields=read_csv(path)
    if not {'language','reference'}<=fields or not rows:
        raise ValueError('Prediction CSV must have language, reference and predictions')
    methods=[m for m in ['greedy','beam_lm','prediction'] if m in fields]
    if not methods: raise ValueError('No supported prediction column')
    out=[]
    for r in rows:
        lang=r['language'].strip()
        ref=normalize(r['reference'])
        if not lang or not ref: raise ValueError('Empty language/reference')
        if any(r[m] is None for m in methods): raise ValueError('Missing prediction field; empty string is allowed')
        for m in methods:
            row={'language':lang,'reference':ref,'method':m,'prediction':normalize(r[m])}
            # Timing is optional and only meaningful when both measured fields are present.
            timing=['duration_seconds',f'{m}_seconds'] if f'{m}_seconds' in fields else ['duration_seconds','inference_seconds'] if len(methods)==1 else []
            if timing and all(k in fields for k in timing):
                a,b=(r[k] for k in timing)
                if a or b:
                    try: a,b=float(a),float(b)
                    except (ValueError,TypeError): raise ValueError('Invalid timing')
                    if not math.isfinite(a) or not math.isfinite(b) or a<=0 or b<0: raise ValueError('Invalid timing')
                    row.update(duration_seconds=a,inference_seconds=b)
            out.append(row)
    keys=Counter((r['language'].strip(),normalize(r['reference'])) for r in rows)
    matched=None
    if manifest is not None:
        refs,cols=read_csv(manifest)
        if not {'language','split','transcript'}<=cols: raise ValueError('Invalid test manifest')
        if any(r['split']!='test' for r in refs): raise ValueError('Manifest contains non-test samples')
        expected=Counter((r['language'].strip(),normalize(r['transcript'])) for r in refs)
        matched=keys==expected
        if not matched: raise ValueError('Prediction references do not match the complete held-out manifest')
    return out,matched

def score(row):
    ref,hyp=row['reference'],row['prediction']
    c=edit_counts(ref,hyp)
    w=edit_counts(ref.split(),hyp.split())
    return dict(row,char_ref=len(ref),word_ref=len(ref.split()),char_sub=c[0],char_del=c[1],char_ins=c[2],
                word_sub=w[0],word_del=w[1],word_ins=w[2],exact=int(ref==hyp),empty=int(not hyp))

def aggregate(rows):
    if not rows: raise ValueError('No samples')
    keys=['char_ref','word_ref','char_sub','char_del','char_ins','word_sub','word_del','word_ins','exact','empty']
    totals={k:sum(r[k] for r in rows) for k in keys}
    n=len(rows)
    result=dict(samples=n,**totals,
                cer=sum(totals[k] for k in ('char_sub','char_del','char_ins'))/totals['char_ref'],
                wer=sum(totals[k] for k in ('word_sub','word_del','word_ins'))/totals['word_ref'],
                exact_match_rate=totals['exact']/n,empty_rate=totals['empty']/n)
    timed=[r for r in rows if 'duration_seconds' in r and 'inference_seconds' in r]
    result['timed_samples']=len(timed)
    result['rtf']=sum(r['inference_seconds'] for r in timed)/sum(r['duration_seconds'] for r in timed) if len(timed)==n else None
    result['mean_inference_seconds']=sum(r['inference_seconds'] for r in timed)/n if len(timed)==n else None
    return result

def evaluate(rows):
    groups=defaultdict(list)
    methods=defaultdict(list)
    for r in rows:
        s=score(r)
        groups[(r['method'],r['language'])].append(s)
        methods[r['method']].append(s)
    by_language=[dict(method=m,language=l,**aggregate(v)) for (m,l),v in sorted(groups.items())]
    overall=[]
    for m,rs in sorted(methods.items()):
        per=[r for r in by_language if r['method']==m]
        overall.append(dict(method=m,**aggregate(rs),macro_cer=sum(r['cer'] for r in per)/len(per),
                            macro_wer=sum(r['wer'] for r in per)/len(per)))
    return by_language,overall
