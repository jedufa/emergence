"""Independent proofs of the observed scalar recurrences and their action machines."""
from collections import defaultdict
from itertools import product

from .archive import require

def clip(x):
    return min(1023,max(-1023,x))


def price(choice,target):
    return 84 if choice==target else 12 if choice in (0,5) else 48


class Replay:
    def __init__(self,person):
        from examples.research.duet.autopilot.lifetime.reversal_review import observer
        self.person = p = person
        self.net = observer.Controller(p.left,p.right,p.snapshot[4:11],96)
        self.initial = tuple(p.snapshot[11:11+p.n])
        self.cues,gather,packets,flips,self.pauses = observer.schedule(p.family,p.seed)
        self.tape = [self.cues.index(k) for packet in packets for k in packet]
        self.goals = [[5*int((c in gather)^(flips[0]<=t//4<flips[1])) for c in self.cues]
                      for t in range(64)]
        self.gaps = {28:self.pauses[7],48:self.pauses[12]}
        self.pre,self.post = {},{}
        self.baseline = [self.train(b) for b in (0,1)]
        for t in self.gaps:
            self.pre[t] = tuple(z['before'][t] for z in self.baseline)
            self.post[t] = tuple(z['after'][t] for z in self.baseline)

    def advance(self,h,stream):
        return self.net.advance(h,stream)

    def winner(self,h):
        return self.net.choose(h)[0]

    def train(self,b,stop=48,event=None,clamp=False,override=None):
        h = self.initial
        prices,decisions,before,after = [],[],{},{}
        for i,k in enumerate(self.tape[:stop]):
            reading = self.cues[k] if override is None else override[i]
            offered = self.advance(h,reading)
            a = self.winner(offered)
            f = price(a,abs(5*b-self.goals[i][k]))
            if clamp:
                f = self.baseline[b]['prices'][i]
            if i+1==event:
                require(f!=48,'selected payment is neutral')
                f = 96-f
            decisions.append(a)
            prices.append(f)
            h = self.advance(offered,[f])
            if i+1 in self.gaps:
                before[i+1] = h
                h = self.advance(h,[48]*self.gaps[i+1])
                after[i+1] = h
        return dict(prices=prices,actions=decisions,before=before,after=after)


def sat(x):
    return min(1023,max(-1023,x))


def sign(x):
    return int(x>0)-int(x<0)


def interval(weights,box,low,high):
    positive = sum(w*box[i][0 if w>0 else 1] for i,w in weights if i>=0)
    negative = sum(w*box[i][1 if w>0 else 0] for i,w in weights if i>=0)
    sense = sum(w for i,w in weights if i<0)
    return sat(positive+min(low*sense,high*sense)),sat(negative+max(low*sense,high*sense))


def masks(h):
    return product(*(range(sign(lo),sign(hi)+1) for lo,hi in h))


ALPHABET = (12,24,40,48,56,72,84)


class Machine:
    def __init__(self,rr,r):
        self.rr,self.r = rr,r
        self.mode,self.axis = r['mode'],int(r['row'])
        self.weights = {x:int(r['b'+str(x)]) for x in ALPHABET}
        self.diagonal = int(r['diagonal'])
        pre = [h for t in (28,48) for h in rr.post[t]]
        # Expand the supplied identities symbolically against all four starts.
        rel = [(ord(c.upper())-65,1 if c.isupper() else -1) if c!='0'
               else (0,0) for c in r['aliases']]
        require(len(rel)==len(rr.net.zero),'alias length')
        self.active = [i for i,(k,d) in enumerate(rel) if d==1 and k==i]
        self.aliases = [(self.active.index(k),d) if d else (0,0) for k,d in rel]
        self.j = self.active.index(self.axis)
        formulas = []
        for i,link in enumerate(rr.net.links):
            v = [link[0]]+[0]*len(self.active)
            for w,(k,d) in zip(link[1:],self.aliases):
                v[1+k]+=w*d
            formulas.append(v)
        for i,(k,d) in enumerate(rel):
            require(all(h[i]==d*h[k] for h in pre) and
                    formulas[i]==[d*v for v in formulas[k]],'four-start identity')
        self.rows = [[(i-1,w) for i,w in enumerate(formulas[k]) if w] for k in self.active]
        self.start = [self.read(x) for x in pre]
        self.hull = [(min(x[i] for x in pre),max(x[i] for x in pre)) for i in self.active]
        while True:
            image = [interval(row,self.hull,12,84) for row in self.rows]
            new = [(min(a,c),max(b,d)) for (a,b),(c,d) in zip(self.hull,image)]
            if new==self.hull:
                break
            self.hull=new
        eq = dict(self.rows[self.j])
        require(eq.pop(self.j,0)==self.diagonal,'self term')
        sense = eq.pop(-1,0)
        if self.mode=='next':
            require(sense==0,'delayed axis has no sensory link')
        for x in ALPHABET:
            h = self.advance_box(self.hull,x) if self.mode=='next' else self.hull
            require(all(h[k][0]==h[k][1] for k in eq),'parent is variable')
            require(sense*x+sum(w*h[k][0] for k,w in eq.items())==self.weights[x],'bias')
        self.cache = {}
        self.labels,self.edges,self.zpath = {},{},{}
        self.graph()
        self.refine()

    def read(self,h):
        return (self.rr.advance(h,[12]) if self.mode=='next' else h)[self.axis]

    def advance_box(self,h,x):
        return [interval(row,h,x,x) for row in self.rows]

    def advance(self,z,x):
        return clip(self.weights[x]+self.diagonal*z)

    def winner(self,z,cue):
        a,b = cue
        h = self.hull.copy()
        if self.mode=='row':
            h[self.j]=(z,z)
        h = self.advance_box(h,a)
        if self.mode=='next':
            h[self.j]=(z,z)
        h = self.advance_box(h,b)
        key = tuple((sign(low),sign(high)) for low,high in h)
        if key not in self.cache:
            actions = {self.rr.winner(tuple(d*v[k] for k,d in self.aliases)) for v in masks(key)}
            require(len(actions)==1,'interval does not determine winner')
            self.cache[key]=actions.pop()
        return self.cache[key]

    def graph(self):
        for i,z in enumerate(self.start):
            self.zpath[z]=(i,'')
        todo = list(self.zpath)
        for z in todo:
            actions,successors = [],[]
            for k,cue in enumerate(self.rr.cues):
                a = self.winner(z,cue)
                actions.append(a)
                offered = self.advance(self.advance(z,cue[0]),cue[1])
                for b in (0,1):
                    q = self.advance(offered,price(a,5*b))
                    successors.append(q)
                    if q not in self.zpath:
                        todo.append(q)
                        start,path = self.zpath[z]
                        self.zpath[q]=(start,path+str(2*k+b))
            self.labels[z] = tuple(actions)
            self.edges[z] = tuple(successors)
        require(len(self.labels)==int(self.r['reachable']),'reachable states')

    def refine(self):
        # Split individual blocks by future output. Keep every level so the
        # shortest distinguishing word can be reconstructed after stabilization.
        groups = defaultdict(list)
        for z,label in self.labels.items():
            groups[label].append(z)
        blocks = list(groups.values())
        history = []
        while True:
            labels = {z:i for i,group in enumerate(blocks) for z in group}
            history.append(labels)
            new = []
            for group in blocks:
                if len(group)<2:
                    new.append(group)
                    continue
                parts=defaultdict(list)
                for z in group:
                    parts[tuple(labels[q] for q in self.edges[z])].append(z)
                new.extend(parts.values())
            if len(new)==len(blocks):
                break
            blocks=new
        self.history=history
        require(len(blocks)==int(self.r['classes']) and len(history)==int(self.r['depth']),
                'minimal state count')
        for j in (0,1):
            require(self.distance(*self.start[2*j:2*j+2])==int(self.r['gap'+str(j+1)]),
                    'archived splits')

    def distance(self,a,b):
        return next((d for d,l in enumerate(self.history,1) if l[a]!=l[b]),0)

    def word(self,a,b):
        d = self.distance(a,b)
        require(d>0,'unobservable pair')
        out = ''
        while d>1:
            labels = self.history[d-2]
            k = next(i for i,(x,y) in enumerate(zip(self.edges[a],self.edges[b]))
                     if labels[x]!=labels[y])
            out += str(k)
            a,b = self.edges[a][k],self.edges[b][k]
            d-=1
        k = next(i for i,(x,y) in enumerate(zip(self.labels[a],self.labels[b])) if x!=y)
        return out+str(2*k)

    def experiment(self):
        # From the same archived state and offer, toggle only that offer's
        # task payment. Ask how soon a shared future can expose the edit.
        best = (0,)
        for i,s in enumerate(self.start):
            for k,a in enumerate(self.labels[s]):
                if a not in (0,5):
                    continue
                x,y = self.edges[s][2*k:2*k+2]
                d = self.distance(x,y)
                if d>best[0]:
                    best = (d,i,k,x,y)
        return best

    def trace(self,trial):
        d,i,k,x,y = trial
        rr = self.rr
        before=rr.post[(28,48)[i//2]][i%2]
        offered=rr.advance(before,rr.cues[k])
        a=rr.winner(offered)
        states=[rr.advance(offered,[price(a,t)]) for t in (0,5)]
        require(list(map(self.read,states))==[x,y],'edited start')
        word=self.word(x,y)
        rows=[]
        for j,c in enumerate(word):
            cue,b=divmod(int(c),2)
            q=[rr.advance(h,rr.cues[cue]) for h in states]
            answers=list(map(rr.winner,q))
            require((answers[0]!=answers[1])==(j==d-1),'witness split')
            rows.append(dict(cue=cue,target=b*5,actions=answers,states=q))
            states=[rr.advance(h,[price(answer,5*b)]) for h,answer in zip(q,answers)]
        return dict(seed=rr.person.seed,uid=rr.person.uid,gap=1+i//2,arm=i%2,
                    first_cue=k,first_choice=a,prices=[price(a,t) for t in (0,5)],
                    scalar_pair=[x,y],shortest_future=d,trace=rows)
