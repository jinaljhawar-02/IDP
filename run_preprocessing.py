"""Run a reproducible self-test, then preprocess optional user WAV files."""
from pathlib import Path
import json, io, unittest, zipfile, platform
import numpy as np
import scipy
from scipy.io import wavfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audio_cleaning import prepare_audio, read_wav, write_wav, CleaningConfig
from test_audio_cleaning import AudioTests, signal

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/'inputs'
OUT=ROOT/'results'
INPUT.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
stream=io.StringIO()
tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(AudioTests))
log=stream.getvalue()
print(log)
(OUT/'test_log.txt').write_text(log,encoding='utf-8')
if not tests.wasSuccessful():
    raise SystemExit('Unit tests failed; fix before processing.')

# Controlled artificial waveform, not speech: quiet edges, stereo, DC and 44.1 kHz.
sr=44100
x=np.r_[np.zeros(sr//2),signal(sr),np.zeros(sr//2)]
fixture=np.stack([x+.04,x*.8+.04],axis=1)
records=[]
profiles={'baseline':CleaningConfig(),'optional_demo':CleaningConfig(remove_dc=True,trim_silence=True,peak_normalize=True)}
fig,ax=plt.subplots(3,1,figsize=(9,7),layout='constrained')
ax[0].plot(np.arange(len(fixture))/sr,fixture[:,0],lw=.7)
ax[0].set(title='Artificial fixture — before (channel 1)',ylabel='Amplitude')
for i,(name,cfg) in enumerate(profiles.items(),1):
    y,native,r=prepare_audio(fixture,sr,cfg)
    records.append(dict(source='synthetic_fixture_not_speech',profile=name,**r))
    ax[i].plot(np.arange(len(y))/native,y,lw=.7)
    ax[i].set(title=f'After — {name} (16 kHz mono)',ylabel='Amplitude')
ax[-1].set_xlabel('Seconds')
fig.savefig(OUT/'preprocessing_comparison.png',dpi=150)
plt.close(fig)

# Real WAVs are kept local. Only metadata, not audio, enters results ZIP.
files=sorted(p for p in INPUT.iterdir() if p.is_file() and p.suffix.lower()=='.wav')
for i,path in enumerate(files,1):
    name=f'clip_{i:03d}'
    try:
        rate,wav=read_wav(path)
        y,rate,r=prepare_audio(wav,rate)
        write_wav(OUT/f'{name}_clean.wav',rate,y)
        records.append(dict(source=name,profile='baseline',**r))
        print(f'{name}: {r["before"]["sample_rate"]} Hz -> {rate} Hz; flags: {r["flags"]}')
    except Exception as exc:
        records.append(dict(source=name,profile='baseline',error_type=type(exc).__name__))
        print(f'{name}: could not process ({type(exc).__name__})')
report=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            tests_run=tests.testsRun,tests_passed=tests.wasSuccessful(),
            real_wav_inputs=len(files),real_wav_successes=sum(r['source'].startswith('clip_') and 'error_type' not in r for r in records),
            records=records,
            limitations=['Artificial fixture is not evidence of speech recognition quality.',
              'No noise removal or voice activity detection; quiet threshold is diagnostic only.',
              'Default profile uses scipy polyphase resampling; not numerically identical to historical librosa resampling.',
              'Optional gain/trim/DC processing has not been validated for ASR accuracy and is disabled on real WAVs.'])
(OUT/'preprocessing_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
archive=OUT/'preprocessing_results.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in ['test_log.txt','preprocessing_report.json','preprocessing_comparison.png']:
        z.write(OUT/name,arcname=name)
print(f'Completed: {tests.testsRun} tests passed; {len(files)} real WAV inputs.')
print(f'Upload this result: {archive}')
if not files:
    print('No real speech WAV provided. Add a short WAV to inputs and rerun for real-audio evidence.')
