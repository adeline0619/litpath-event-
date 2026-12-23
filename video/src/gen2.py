import sys
from tts import *;from lines import L
s=int(sys.argv[1]);D=dict(L)
for k in ['4a','4b','5a','5b']: save(f'takes/{k}_v4_s{s}.wav',synth(D[k],4,.88,14,s))
save(f'takes/1a_v4_s{s+10}.wav',synth('아이 영어는, 어디서부터?',4,.85,14,s+10))
save(f'takes/1a_v4_s{s+20}.wav',synth('우리 아이 영어는 어디서부터?',4,.88,14,s+20))
