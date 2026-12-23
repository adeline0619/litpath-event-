import numpy as np,wave
from scipy.signal import butter,sosfilt,fftconvolve,resample_poly
SR=48000;N=45*SR;rng=np.random.default_rng(3)
P={'1a':(14,.41,.7),'1b':(1,.46,2.7),'2a':(1,.51,7.1),'2b':(1,.54,11.1),'3a':(3,.49,20.0),'3b':(1,.60,24.2),'4a':(2,.56,33.2),'4b':(1,.54,35.5),'5a':(1,.50,39.4),'5b':(1,.52,41.6)}
vo=np.zeros(N)
for k,(s,on,t) in P.items():
    w=wave.open(f'takes/{k}_v4_s{s}.wav');x=np.frombuffer(w.readframes(10**9),np.int16)/32768.;x=resample_poly(x,160,147)
    x=sosfilt(butter(2,80,'hp',fs=SR,output='sos'),x);a=x[np.abs(x)>.02];x*=.11/np.sqrt((a**2).mean());n=480;x[:n]*=np.linspace(0,1,n);x[-n:]*=np.linspace(1,0,n)
    i=int((t-on)*SR);x=x[:N-i];vo[i:i+len(x)]+=x
mu=np.zeros((N+SR*4,2));f=lambda m:440*2**((m-69)/12)
def add(b,t,x,g,pan=0):
    i=max(0,int(t*SR));x=x[:max(0,len(b)-i)];b[i:i+len(x),0]+=x*g*(1-pan*.5);b[i:i+len(x),1]+=x*g*(1+pan*.5)
def key(m,d):
    t=np.arange(int(d*SR))/SR;F=f(m);return (np.sin(2*np.pi*F*t+.7*np.exp(-t*5)*np.sin(2*np.pi*2*F*t))+.22*np.sin(4*np.pi*F*t)*np.exp(-t*3))*np.exp(-t*1.7)*np.minimum(1,t/.006)*np.minimum(1,(d-t)/.05)
def pad(m,d):
    t=np.arange(int(d*SR))/SR;e=np.minimum(1,t/.9)*np.minimum(1,(d-t)/.9);return sum(np.sin(2*np.pi*f(m)*(1+c)*t+j) for j,c in enumerate([-.0015,0,.0015]))/3*e
beat=60/80;bar=4*beat   # 45초 = 15마디
C=[(48,[60,64,67,71]),(45,[60,64,67,69]),(53,[60,64,65,69]),(43,[59,62,65,67])]
Mel=[76,None,79,None,74,None,72,None]
for b in range(15):
    r_,c=C[b%4] if b<14 else C[0];t=b*bar
    for m in c: add(mu,t,pad(m,bar+.9),.035,(m%5-2)*.2)
    add(mu,t,pad(r_,bar+.5),.075)
    if b==14:
        for i,m in enumerate([60,64,67,72,76]): add(mu,t+i*.09,key(m,2.9),.07,(i-2)*.2)
        continue
    for i,j in enumerate([0,2,1,3,2,1,3,2]): add(mu,t+i*beat/2+rng.uniform(-.006,.006),key(c[j]+(12 if i%4==3 else 0),1.6),.055+.02*(i%4==0),((i%4)-1.5)*.3)
    if b%2==1:
        for i,m in enumerate([79,76,74,72] if b%4==1 else [77,74,76,72]): add(mu,t+i*beat,key(m,1.8),.04,.2)
    if 2<=b<14:
        for i in range(4):
            q=int(.05*SR);add(mu,t+(i+.5)*beat,sosfilt(butter(2,6000,'hp',fs=SR,output='sos'),rng.standard_normal(q))*np.exp(-np.arange(q)/SR*90),.02,.3)
fx=np.zeros_like(mu)
def swish(d=.7,lo=700,hi=3500):
    n=int(d*SR);e=np.sin(np.linspace(0,np.pi,n))**2;return sosfilt(butter(2,[lo,hi],'bp',fs=SR,output='sos'),rng.standard_normal(n))*e
def pop(F=620):
    t=np.arange(int(.13*SR))/SR;return np.sin(2*np.pi*(F*t+90*t*t*8))*np.exp(-t*38)
def thud():
    t=np.arange(int(.16*SR))/SR;return np.sin(2*np.pi*150*t*np.exp(-t*3))*np.exp(-t*32)
def bell(m):
    t=np.arange(int(1.6*SR))/SR;return (np.sin(2*np.pi*f(m)*t)+.3*np.sin(2*np.pi*2.76*f(m)*t)*np.exp(-t*6))*np.exp(-t*3.5)
for c in [4.6,17.6,31.65]: add(fx,c,swish(),.16)
for t in [6.4,6.7,8.4,10.0,11.6,14.7]: add(fx,t,swish(.45,1200,6000),.07)
for i in range(4): add(fx,.5+i*.32,thud(),.13,-.4)
for i in range(6): add(fx,1.43+i*.5,thud(),.09,.4)
for i,t in enumerate([7.1,7.72,8.65,9.65]): add(fx,t,bell([72,76,79,84][i]),.05)
for G in [20.1,21.05,22.05]:
    for j in range(3): add(fx,G+j*.2+.5,pop(520+j*90),.09)
for t in [26.95,28.3,11.4,12.1,33.0,35.3,39.1,39.9]: add(fx,t,pop(),.08)
for i in range(10): add(fx,28.8+i*.16,pop(760+i*30),.05)
for i in range(11): add(fx,40.4+i*.1,swish(.03,2000,7000),.12)
for i,m in enumerate([79,84,88]): add(fx,33.7+i*.12,bell(m),.03);add(fx,41.4+i*.1,bell(m-7),.03)
n=int(1.8*SR);ir=rng.standard_normal((n,2))*np.exp(-np.arange(n)/SR*4)[:,None];ir=sosfilt(butter(2,[300,5000],'bp',fs=SR,output='sos'),ir,axis=0);ir/=np.sqrt((ir**2).sum(0))
wet=lambda x,g:x+g*np.stack([fftconvolve(x[:,c],ir[:,c])[:len(x)] for c in(0,1)],1)
mu=wet(mu,.3)[:N];fx=wet(fx,.15)[:N]
# 음성이 나올 때 음악을 낮춤
env=np.convolve(np.abs(vo),np.ones(4800)/4800,'same');act=(env>.008).astype(float);k=int(.35*SR);act=np.convolve(np.maximum.reduce([np.roll(act,-int(.15*SR)),act,np.roll(act,int(.25*SR))]),np.ones(k)/k,'same')
mu*=.042/np.sqrt((mu**2).mean());mu*=(1-.68*act)[:,None]
fade=np.ones(N);fade[-int(.9*SR):]=np.cos(np.linspace(0,np.pi/2,int(.9*SR)));mu[:4800]*=np.linspace(0,1,4800)[:,None]
on=act>.95;print('말할 때 음성/음악 차이 dB',20*np.log10(np.sqrt((vo[on]**2).mean())/np.sqrt((mu[on]**2).mean())))
m=(mu+fx*.8+vo[:,None])*fade[:,None]
w=wave.open('mix.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);p=np.abs(m).max();w.writeframes((m/p*.9*32767).astype(np.int16).tobytes());w.close()
