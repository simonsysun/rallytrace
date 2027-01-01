"""Generate the CUDA port from the locked CPU implementation. Source drift is a hard error."""
import hashlib
import re
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here.parent/'fourth.cpp').read_text()
if hashlib.sha256(src.encode()).hexdigest() != '4a6ca0d0a512d6e2665b6919b4b1fcd9c2c4025bb8c65f862be82caee24c58f8':
    raise RuntimeError('expected the locked fourth.cpp')

def part(a, b):
    start=src.index(a)
    return src[start:src.index(b,start)]

# A pixel, a proposal, or a score runs per CUDA thread. Preserve scalar accumulation order.
types = part('constexpr int W', 'using Frame')
brightness = part('auto p=frames[t*N+j]', '\n')
flash = part('flash[i] = (4', '\n')
candidate = part('        float d = flash[i]', '\n    }\n    stable_sort(dots')
candidate = candidate.replace('continue;', 'return;').replace('dots.push_back({','Dot p={').replace('value,yellow});','value,yellow};')
scoring = part('float relative(', '// Favor') + part('// Fit a translation','\n}\n\nextern "C"')
scoring = re.sub(r'^(float|void|Step) (\w+)\(', r'__device__ \1 \2(', scoring, flags=re.M)
for fn in ('color', 'describe', 'context', 'verify', 'recenter'):
    t = 't' if fn in ('color','describe') else '4'
    if fn=="context":
        scoring=scoring.replace("float context(", "float context(Work& wdata, ").replace("    auto dist=[]", "    auto &flash=wdata.flashes[3];\n    auto dist=[]")
        continue
    scoring = re.sub(r'(__device__ \w+ '+fn+r'\()([^\n]+\{)',r'\1Work& wdata, \2\n    auto &light=wdata.light, &flash=wdata.flashes['+t+'-1];',scoring)
# A C++ "auto" declaration cannot combine references to arrays of different ranks.
scoring = scoring.replace('auto &light=wdata.light, &flash=', 'auto &light=wdata.light; auto &flash=')
scoring = scoring.replace('+color(q,', '+color(wdata,q,')
scoring = scoring.replace('sort(support,support+3);',
    'order(support[0],support[1]);order(support[1],support[2]);order(support[0],support[1]);')
# Use CUDA scalar min/max with explicit nested calls in place of initializer_list overloads.
def nested(m):
    f,items=m.groups()
    val,*rest=items.split(',')
    for item in rest:
        val=f+'('+val+','+item+')'
    return val
scoring = re.sub(r'(min|max)\(\{([^}]+)\}\)', nested, scoring)
score = part('        float pairs=0,base=track', '\n        if(score>best)')
score = score.replace('context(pool,','context(wdata,pool,').replace('verify(p,','verify(wdata,p,')
decide = part('        if(score>best)', '\n}').replace('recenter(result,','recenter(wdata,result,')
cu = (here/'port.cu.in').read_text()
for token,value in dict(TYPES=types, LIGHT=brightness, FLASH=flash, FIND=candidate, 
                        SCORING=scoring, SCORE=score, DECIDE=decide).items():
    assert cu.count('@'+token+'@')==1
    cu=cu.replace('@'+token+'@',value)
(here/'gpu.cu').write_text(cu)
