import sys
from tts import *;from lines import L
v,s=int(sys.argv[1]),int(sys.argv[2])
for k,t in L: save(f'takes/{k}_v{v}_s{s}.wav',synth(t,v,0.88,14,s))
