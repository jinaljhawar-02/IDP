from pathlib import Path
import json, csv, io, unittest, zipfile, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from evaluation import load_predictions,evaluate
from test_evaluation import MetricTests

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
stream=io.StringIO()
tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MetricTests))
log=stream.getvalue()
print(log)
(OUT/'test_log.txt').write_text(log,encoding='utf-8')
if not tests.wasSuccessful(): raise SystemExit('Metric tests failed')
pred=ROOT/'inputs'/'test_predictions.csv'
manifest=ROOT.parent/'inputs'/'test_manifest.csv'
if not pred.is_file():
    raise SystemExit('Download Experiment 010 test_predictions.csv from Google Drive into asr_evaluation/inputs; then rerun.')
if not manifest.is_file(): raise SystemExit('Missing existing Phase 1 inputs/test_manifest.csv. Restore it before running.')
rows,matched=load_predictions(pred,manifest)
by_lang,overall=evaluate(rows)
def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
write_csv(OUT/'language_metrics.csv',by_lang)
write_csv(OUT/'overall_metrics.csv',overall)
langs=sorted({r['language'] for r in by_lang})
methods=sorted({r['method'] for r in by_lang})
labels={'en_us':'English','hi_in':'Hindi','ml_in':'Malayalam'}
names={'beam_lm':'Beam + LM (known lang.)','greedy':'Greedy','prediction':'Prediction'}
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
x=np.arange(len(langs));width=.8/len(methods)
for ax,key in zip(axs,['cer','wer']):
    for i,m in enumerate(methods):
        lookup={r['language']:r[key]*100 for r in by_lang if r['method']==m}
        ax.bar(x+(i-(len(methods)-1)/2)*width,[lookup.get(l,np.nan) for l in langs],width,label=names.get(m,m))
    ax.set(title=key.upper(),ylabel='Error rate (%)',xticks=x,xticklabels=[labels.get(l,l) for l in langs])
    ax.grid(axis='y',alpha=.2);ax.legend()
fig.suptitle('Held-out ASR evaluation — error rates (lower is better)')
fig.savefig(OUT/'language_comparison.png',dpi=160)
plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
for i,m in enumerate(methods):
    lookup={r['language']:r['empty_rate']*100 for r in by_lang if r['method']==m}
    ax.bar(x+(i-(len(methods)-1)/2)*width,[lookup.get(l,np.nan) for l in langs],width,label=names.get(m,m))
ax.set(title='Empty predictions by language',ylabel='Empty predictions (%)',xticks=x,xticklabels=[labels.get(l,l) for l in langs],ylim=(0,100))
ax.legend();ax.grid(axis='y',alpha=.2)
fig.savefig(OUT/'empty_predictions.png',dpi=160)
plt.close(fig)
report=dict(tests_run=tests.testsRun,tests_passed=tests.wasSuccessful(),
            test_manifest_matched=matched,prediction_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),
            test_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            by_language=by_lang,overall=overall,
            normalization='NFC and whitespace collapse; case and punctuation retained; CER counts Unicode code points including spaces; WER whitespace tokens',
            limitations=['Metrics use supplied reference/prediction pairs; exact manifest reference multiset match does not independently verify audio alignment.',
                         'No per-utterance/inference-method timings in historical Experiment 010 prediction CSV; RTF is null unless complete measured timing is supplied.',
                         'Known-language beam+LM uses reference language metadata, unlike language-agnostic recognition.',
                         'Macro averages language-level CER/WER equally; micro weights the reference units. WER/CER may exceed 100%.',
                         'Error operation breakdown uses deterministic alignment tie handling; alternative equally optimal alignments can differ.',
                         'Fixed held-out FLEURS subset, not full FLEURS, not YouTube performance. Do not tune on this set.'])
(OUT/'evaluation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
archive=OUT/'evaluation_results.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ['test_log.txt','language_metrics.csv','overall_metrics.csv','language_comparison.png','empty_predictions.png','evaluation_report.json']:
        z.write(OUT/name,arcname=name)
for r in by_lang: print(f'{r["language"]} | {r["method"]} | n={r["samples"]} | CER {r["cer"]:.2%} | WER {r["wer"]:.2%}')
print('Reference manifest matched:',matched)
print('Results:',archive)
