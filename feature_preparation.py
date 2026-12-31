"""Timestamped inference chunks, log-Mel features and CTC preparation.

Input is already-standardized 16 kHz mono float audio from Phase 2.
Feature implementation follows the old recipe but is not checkpoint-verified.
"""
import csv, hashlib, json, unicodedata
from pathlib import Path
import numpy as np
from scipy.io import wavfile

SR=16000
N_FFT=400
HOP=160
N_MELS=80
MAX_SECONDS=20
STRIDE=4  # historical CNN; change only after confirming team architecture

def validate_audio(waveform):
    x=np.asarray(waveform)
    if x.ndim!=1 or not x.size or x.dtype.kind!='f' or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite mono float waveform')
    return x.astype(np.float32,copy=False)

def segment_audio(waveform, max_seconds=20, overlap_seconds=2):
    x=validate_audio(waveform)
    window=round(max_seconds*SR)
    overlap=round(overlap_seconds*SR)
    if not 0<=overlap<window:
        raise ValueError('Invalid window/overlap')
    start=0
    while start<len(x):
        end=min(start+window,len(x))
        yield start,end,x[start:end]
        if end==len(x):
            break
        start=end-overlap

def _hz_to_mel(hz):
    hz=np.asarray(hz,dtype=float)
    return np.where(hz<1000,hz/(200/3),15+np.log(np.maximum(hz,1000)/1000)/(np.log(6.4)/27))

def _mel_to_hz(mel):
    return np.where(mel<15,mel*(200/3),1000*np.exp((mel-15)*np.log(6.4)/27))

def mel_filterbank():
    edges=_mel_to_hz(np.linspace(0,_hz_to_mel(SR/2),N_MELS+2))
    fft_hz=np.fft.rfftfreq(N_FFT,1/SR)
    slopes=(edges[:,None]-fft_hz[None,:])
    lower=-slopes[:-2]/np.diff(edges)[:-1,None]
    upper=slopes[2:]/np.diff(edges)[1:,None]
    return np.maximum(0,np.minimum(lower,upper))*(2/(edges[2:]-edges[:-2]))[:,None]

MEL_FILTERS=mel_filterbank()

def logmel_features(waveform):
    x=validate_audio(waveform)
    if len(x)>MAX_SECONDS*SR:
        raise ValueError('Segment or select <=20 seconds first')
    padded=np.pad(x,(N_FFT//2,N_FFT//2))
    frames=np.lib.stride_tricks.sliding_window_view(padded,N_FFT)[::HOP]
    # Periodic Hann window; centered constant padding, power spectrum, Slaney Mel.
    window=np.hanning(N_FFT+1)[:-1]
    power=np.abs(np.fft.rfft(frames*window,axis=-1))**2
    mel=power@MEL_FILTERS.T
    db=10*np.log10(np.maximum(mel,1e-10))-10*np.log10(max(float(mel.max()),1e-10))
    db=np.maximum(db,-80)
    out=(db-db.mean(axis=0))/(db.std(axis=0)+1e-5)
    return out.astype(np.float32)

def read_clean_wav(path):
    sr,x=wavfile.read(path)
    if sr!=SR or x.ndim!=1:
        raise ValueError('Use Phase 2 to create 16 kHz mono WAV first')
    if x.dtype==np.uint8:
        x=(x.astype(np.float32)-128)/128
    elif x.dtype.kind=='i':
        x=x.astype(np.float64)/(2**(x.dtype.itemsize*8-1))
    return validate_audio(x)

def normalize_text(s):
    return ' '.join(unicodedata.normalize('NFC',s).split())

def train_vocabulary(records):
    return {c:i+1 for i,c in enumerate(sorted({c for r in records if r['split']=='train' for c in r['transcript']}))}

def ctc_required(labels):
    return len(labels)+sum(a==b for a,b in zip(labels,labels[1:]))

def ctc_possible(frames,labels,stride=STRIDE):
    if stride<1: raise ValueError('Invalid stride')
    return (frames+stride-1)//stride>=ctc_required(labels)

def prepare_training_manifest(manifest, out):
    """Use actual paired utterances, NOT arbitrary overlapping chunks.
    CSV paths are relative to the manifest folder or absolute. Private outputs.
    Raises on cross-split duplicate waveform or same-language transcript.
    """
    manifest=Path(manifest)
    out=Path(out)
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'clip_id','path','language','split','transcript'}<=set(reader.fieldnames or []):
            raise ValueError('Missing required manifest columns')
        rows=list(reader)
    if not rows: raise ValueError('Manifest is empty')
    seen_ids=set()
    hashes={}
    refs={}
    validated=[]
    for r in rows:
        clip=r['clip_id'].strip()
        lang=r['language'].strip()
        split=r['split'].strip()
        ref=normalize_text(r['transcript'])
        if not clip or clip in seen_ids or not lang or split not in {'train','validation','test'} or not ref:
            raise ValueError(f'Invalid ID, language, split or reference: {clip}')
        seen_ids.add(clip)
        path=manifest.parent/Path(r['path'])
        x=read_clean_wav(path)
        if len(x)>SR*MAX_SECONDS: raise ValueError(f'{clip}: >20s; needs actual aligned reference, not copied whole transcript')
        if np.max(np.abs(x))<=1e-8: raise ValueError(f'{clip}: silent audio')
        digest=hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f'{clip}: duplicate standardized waveform')
        hashes[digest]=split
        key=(lang,ref)
        if key in refs and refs[key]!=split:
            raise ValueError(f'{clip}: reference overlaps dataset splits')
        refs[key]=split
        validated.append(dict(clip_id=clip,path=str(path),language=lang,split=split,transcript=ref,sha256=digest))
    vocab=train_vocabulary(validated)
    if not vocab: raise ValueError('At least one genuinely paired training utterance is required')
    out.mkdir(parents=True,exist_ok=True)
    (out/'vocabulary.json').write_text(json.dumps({'blank_id':0,'characters':vocab},ensure_ascii=False,indent=2),encoding='utf-8')
    result=[]
    for i,r in enumerate(validated):
        features=logmel_features(read_clean_wav(r['path']))
        unknown=sorted(set(r['transcript'])-vocab.keys())
        labels=None if unknown else [vocab[c] for c in r['transcript']]
        feasible=labels is not None and ctc_possible(len(features),labels)
        file=f'features_{i:05d}.npz'
        # Keep genuine held-out references even when labels cannot be encoded.
        arrays={'features':features}
        if labels is not None: arrays['labels']=np.asarray(labels,dtype=np.int32)
        np.savez_compressed(out/file,**arrays)
        result.append({**r,'feature_file':file,'frames':len(features),'feature_dim':N_MELS,
                       'unknown_character_count':len(unknown),'ctc_feasible':bool(feasible),
                       'eligible_for_training':bool(feasible and r['split']=='train')})
    (out/'index.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(paired_records=len(result),eligible_training_records=sum(r['eligible_for_training'] for r in result),
                records_by_split={s:sum(r['split']==s for r in result) for s in ['train','validation','test']},
                heldout_unknown_character_records=sum(r['split']!='train' and r['unknown_character_count']>0 for r in result),
                vocabulary_size=len(vocab)+1)
