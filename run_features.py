from pathlib import Path
import io, json, unittest, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from feature_preparation import *
from test_feature_preparation import FeatureTests, fixture

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
stream=io.StringIO()
tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FeatureTests))
log=stream.getvalue()
print(log)
(OUT/'test_log.txt').write_text(log,encoding='utf-8')
if not tests.wasSuccessful(): raise SystemExit('Tests failed.')
records=[]
def process(x,source,name):
    chunks=[]
    for i,(start,end,chunk) in enumerate(segment_audio(x)):
        f=logmel_features(chunk)
        np.save(OUT/f'{name}_{i:03d}.npy',f)
        chunks.append(dict(start_sample=start,end_sample=end,start_seconds=start/SR,end_seconds=end/SR,frames=len(f),bands=f.shape[1]))
    records.append(dict(source=source,clip=name,seconds=len(x)/SR,chunks=chunks))
    return chunks

x=fixture(42)
chunks=process(x,'synthetic_non_speech','fixture')
fig,ax=plt.subplots(figsize=(10,3),layout='constrained')
for i,c in enumerate(chunks):
    ax.barh(i,c['end_seconds']-c['start_seconds'],left=c['start_seconds'],height=.6)
ax.set(yticks=range(len(chunks)),yticklabels=[f'Chunk {i+1}' for i in range(len(chunks))],xlabel='Seconds',title='42-second artificial fixture — timestamped chunks')
fig.savefig(OUT/'segmentation.png',dpi=150)
plt.close(fig)

# Reuse cleaned WAVs from Phase 2. These are inference samples, not paired labels.
paths=sorted((ROOT.parent/'audio_preprocessing'/'results').glob('clip_*_clean.wav'))
first_features=None
errors=[]
for i,p in enumerate(paths,1):
    name=f'clip_{i:03d}'
    try:
        process(read_clean_wav(p),'waveform_from_phase2',name)
        if first_features is None: first_features=np.load(OUT/f'{name}_000.npy')
    except Exception as exc:
        errors.append(dict(clip=name,error_type=type(exc).__name__))
if first_features is None:
    first_features=logmel_features(fixture())
    graph_title='Artificial test waveform — normalized log-Mel features'
else:
    graph_title='Phase 2 WAV — normalized log-Mel features (first chunk)'
fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
m=ax.imshow(first_features.T,origin='lower',aspect='auto',cmap='magma',extent=[0,len(first_features)*HOP/SR,0,N_MELS])
ax.set(title=graph_title,xlabel='Approximate frame time (seconds)',ylabel='Mel band')
fig.colorbar(m,ax=ax,label='Normalized log power')
fig.savefig(OUT/'logmel_features.png',dpi=150)
plt.close(fig)
manifest=ROOT/'training_manifest.csv'
paired=None
if manifest.exists():
    paired=prepare_training_manifest(manifest,OUT/'private_training_features')
report=dict(tests_run=tests.testsRun,tests_passed=tests.wasSuccessful(),real_wavs_found=len(paths),
            real_wavs_processed=sum(r['source']=='waveform_from_phase2' for r in records),errors=errors,
            feature_config=dict(sr=SR,n_fft=N_FFT,hop_length=HOP,n_mels=N_MELS,window='periodic Hann',max_seconds=MAX_SECONDS,overlap_seconds=2,ctc_stride_assumption=STRIDE),
            recordings=records,paired_training_preparation=paired,
            limitations=['Artificial waveform tests are not speech recognition results.',
                         'Inference chunks have no labels and are not training examples.',
                         'Use actual aligned <=20s utterance references in optional manifest; never copy one transcript to every chunk.',
                         'No full dataset feature export unless the actual WAV files and manifest are supplied.',
                         'Numerical compatibility with historical librosa/checkpoints is not verified.',
                         'Timestamp chunks overlap; downstream decoding must deduplicate boundary text.'])
(OUT/'feature_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
archive=OUT/'feature_preparation_results.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ['test_log.txt','feature_report.json','segmentation.png','logmel_features.png']:
        z.write(OUT/name,arcname=name)
print(f'{tests.testsRun} tests passed; {report["real_wavs_processed"]}/{len(paths)} Phase 2 WAVs processed.')
print('Paired data:', 'not supplied — no training records claimed' if paired is None else paired)
print('Results:',archive)
