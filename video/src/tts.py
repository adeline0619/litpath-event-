import numpy as np,onnxruntime as ort,json,unicodedata,os,wave
M=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../model/')
S={k:ort.InferenceSession(M+k+'.onnx') for k in['duration_predictor','text_encoder','vector_estimator','vocoder']}
cfg=json.load(open(M+'tts.json'));SR=cfg['ae']['sample_rate'];CH=cfg['ae']['base_chunk_size']*cfg['ttl']['chunk_compress_factor'];LD=cfg['ttl']['latent_dim']*cfg['ttl']['chunk_compress_factor']
idx=np.fromfile(M+'unicode_indexer.bin',dtype=np.int32)
raw=open(M+'voice.bin','rb').read();dims=np.frombuffer(raw[:48],dtype=np.int64);f=np.frombuffer(raw[48:],dtype=np.float32)
n=int(dims[0]);a=n*int(dims[1]*dims[2]);TTL=f[:a].reshape(n,dims[1],dims[2]);DP=f[a:].reshape(n,dims[4],dims[5])
def synth(text,voice,speed=1.0,steps=16,seed=0):
    t='<ko>'+unicodedata.normalize('NFKD',text)+'</ko>'
    ids=np.array([[idx[ord(c)] for c in t]],dtype=np.int64);assert (ids>=0).all(),text
    tm=np.ones((1,1,ids.shape[1]),np.float32);st=TTL[voice:voice+1];sd=DP[voice:voice+1]
    d=S['duration_predictor'].run(None,dict(text_ids=ids,style_dp=sd,text_mask=tm))[0].reshape(-1)/speed
    e=S['text_encoder'].run(None,dict(text_ids=ids,style_ttl=st,text_mask=tm))[0]
    L=int(np.ceil(d[0]*SR/CH));x=np.random.default_rng(seed).standard_normal((1,LD,L)).astype(np.float32);lm=np.ones((1,1,L),np.float32)
    for i in range(steps):
        x=S['vector_estimator'].run(None,dict(noisy_latent=x,text_emb=e,style_ttl=st,text_mask=tm,latent_mask=lm,total_step=np.array([steps],np.float32),current_step=np.array([i],np.float32)))[0]
    return S['vocoder'].run(None,dict(latent=x))[0].reshape(-1)[:int(d[0]*SR)]
def save(p,x):
    w=wave.open(p,'wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(SR);w.writeframes((np.clip(x,-1,1)*32767).astype(np.int16).tobytes());w.close()
def f0(x):
    r=[];W=2048
    for i in range(0,len(x)-W,1024):
        s=x[i:i+W];
        if np.sqrt((s**2).mean())<.02:continue
        s=s-s.mean();c=np.fft.irfft(np.abs(np.fft.rfft(s,2*W))**2)[:W];lo,hi=int(SR/400),int(SR/70);k=lo+c[lo:hi].argmax()
        if c[k]>.5*c[0]:r.append(SR/k)
    return np.median(r) if r else 0
if __name__=='__main__':
    print(dims,SR,[(i.name,i.shape) for i in S['vector_estimator'].get_inputs()])
    for v in range(n):
        x=synth('초등부터 중학 내신, 고등 영어와 수능까지.',v);print(v,round(len(x)/SR,2),round(f0(x)),round(float(np.abs(x).max()),2));save(f'v{v}.wav',x)
