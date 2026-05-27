"""
app.py  –  SentimentIQ  ·  NLP Mini Project 2 (M-DAS)
Redesigned UI: Playfair Display + Plus Jakarta Sans  ·  Deep ink theme
"""

from flask import Flask, request, jsonify, render_template_string, abort
import pickle, re, math, os
import numpy as np

# ── Custom ML classes (must match notebook) ───────────────────────────────────

class LogisticRegression:
    def __init__(self, lr=0.1, epochs=300, l2=0.001):
        self.lr=lr; self.epochs=epochs; self.l2=l2; self.w=None; self.b=0.0
    def _sigmoid(self, z): return 1/(1+np.exp(-np.clip(z,-500,500)))
    def fit(self, X, y):
        n,d=X.shape; self.w=np.zeros(d)
        for _ in range(self.epochs):
            p=self._sigmoid(X@self.w+self.b); err=p-y
            self.w-=self.lr*(X.T@err/n+self.l2*self.w); self.b-=self.lr*err.mean()
    def predict(self, X): return (self._sigmoid(X@self.w+self.b)>=0.5).astype(int)
    def predict_proba(self, X): return self._sigmoid(X@self.w+self.b)

class NaiveBayes:
    def fit(self, X, y):
        self.classes=np.unique(y); self.priors,self.means,self.vars={},{},{}
        for c in self.classes:
            Xc=X[y==c]; self.priors[c]=len(Xc)/len(y)
            self.means[c]=Xc.mean(axis=0); self.vars[c]=Xc.var(axis=0)+1e-9
    def predict(self, X):
        lp=np.array([np.log(self.priors[c])-0.5*np.sum(np.log(2*np.pi*self.vars[c])+(X-self.means[c])**2/self.vars[c],axis=1) for c in self.classes])
        return self.classes[np.argmax(lp,axis=0)]

class DecisionTree:
    def __init__(self, max_depth=10, min_samples=5, max_features=None, n_thresholds=8):
        self.max_depth=max_depth; self.min_samples=min_samples
        self.max_features=max_features; self.n_thresholds=n_thresholds
    def _gini(self,y):
        if len(y)==0: return 0
        p=np.bincount(y,minlength=2)/len(y); return 1-np.sum(p**2)
    def _best_split(self,X,y):
        bg,bf,bt=-1,None,None; base=self._gini(y); nt=len(y)
        for f in range(X.shape[1]):
            col=X[:,f]
            if col.min()==col.max(): continue
            for thr in np.unique(np.percentile(col,np.linspace(10,90,self.n_thresholds))):
                mask=col<=thr; nl,nr=mask.sum(),(~mask).sum()
                if nl<self.min_samples or nr<self.min_samples: continue
                l,r=y[mask],y[~mask]
                pl=np.bincount(l,minlength=2)/nl; pr=np.bincount(r,minlength=2)/nr
                g=base-(nl*(1-np.sum(pl**2))+nr*(1-np.sum(pr**2)))/nt
                if g>bg: bg,bf,bt=g,f,thr
        return bf,bt
    def _build(self,X,y,d):
        if d>=self.max_depth or len(y)<self.min_samples or len(np.unique(y))==1:
            return np.bincount(y,minlength=2).argmax()
        f,t=self._best_split(X,y)
        if f is None: return np.bincount(y,minlength=2).argmax()
        mask=X[:,f]<=t
        return {'f':f,'thr':t,'left':self._build(X[mask],y[mask],d+1),'right':self._build(X[~mask],y[~mask],d+1)}
    def fit(self,X,y): self.tree=self._build(X,y,0)
    def _pred1(self,x,node):
        if not isinstance(node,dict): return node
        return self._pred1(x,node['left'] if x[node['f']]<=node['thr'] else node['right'])
    def predict(self,X): return np.array([self._pred1(x,self.tree) for x in X])

class RandomForest:
    def __init__(self,n_trees=25,max_depth=8,max_features=0.15):
        self.n_trees=n_trees; self.max_depth=max_depth; self.max_features=max_features
    def fit(self,X,y):
        self.trees,self.feat_indices=[],[]; n,d=X.shape
        nf=max(1,int(d*self.max_features))
        for _ in range(self.n_trees):
            idx=np.random.choice(n,n,replace=True); fi=np.random.choice(d,nf,replace=False)
            t=DecisionTree(max_depth=self.max_depth,min_samples=5,n_thresholds=8)
            t.fit(X[np.ix_(idx,fi)],y[idx]); self.trees.append(t); self.feat_indices.append(fi)
    def predict(self,X):
        v=np.stack([t.predict(X[:,fi]) for t,fi in zip(self.trees,self.feat_indices)])
        return (v.mean(axis=0)>=0.5).astype(int)

class KNN:
    def __init__(self,k=7): self.k=k
    def fit(self,X,y): self.X_train=X; self.y_train=y
    def predict(self,X):
        preds=[]; batch=200
        for s in range(0,len(X),batch):
            Xb=X[s:s+batch]
            d=(np.sum(Xb**2,axis=1,keepdims=True)+np.sum(self.X_train**2,axis=1)-2*Xb@self.X_train.T)
            nn=np.argsort(d,axis=1)[:,:self.k]; v=self.y_train[nn]
            preds.append((v.sum(axis=1)>=(self.k/2)).astype(int))
        return np.concatenate(preds)

class StandardScaler:
    def fit(self,X): self.mean=X.mean(axis=0); self.std=X.std(axis=0)+1e-8
    def transform(self,X): return (X-self.mean)/self.std
    def fit_transform(self,X): self.fit(X); return self.transform(X)

class TFIDFVectorizer:
    def __init__(self,max_features=3000,min_df=2):
        self.max_features=max_features; self.min_df=min_df; self.vocab_={}; self.idf_={}
    def _tok(self,t): return re.findall(r"[a-z']+",t.lower())
    def fit(self,corpus):
        n=len(corpus); df={}
        for doc in corpus:
            for tok in set(self._tok(doc)): df[tok]=df.get(tok,0)+1
        f=[(t,c) for t,c in df.items() if c>=self.min_df]; f.sort(key=lambda x:-x[1])
        sel=[t for t,_ in f[:self.max_features]]; self.vocab_={t:i for i,t in enumerate(sel)}
        for t in sel: self.idf_[t]=math.log((n+1)/(df[t]+1))+1
        return self
    def transform(self,corpus):
        V=len(self.vocab_); mat=np.zeros((len(corpus),V),dtype=np.float32)
        for i,doc in enumerate(corpus):
            tokens=self._tok(doc); tf_raw={}
            for t in tokens:
                if t in self.vocab_: tf_raw[t]=tf_raw.get(t,0)+1
            for t,cnt in tf_raw.items():
                mat[i,self.vocab_[t]]=((1+math.log(cnt)) if cnt>0 else 0)*self.idf_[t]
        return mat/(np.linalg.norm(mat,axis=1,keepdims=True)+1e-12)
    def fit_transform(self,corpus): return self.fit(corpus).transform(corpus)

# ── Load model ────────────────────────────────────────────────────────────────

MODEL_PATH = os.environ.get("MODEL_PATH","saved_model/sentiment_model.pkl")
try:
    with open(MODEL_PATH,"rb") as fh: bundle=pickle.load(fh)
    MODEL=bundle["model"]; SCALER=bundle["scaler"]; TFIDF=bundle["tfidf"]
    POS_WORDS=bundle["pos_words"]; NEG_WORDS=bundle["neg_words"]
    MODEL_NAME=bundle["model_name"]; METRICS=bundle["metrics"]
    print(f"✔ Model loaded: {MODEL_NAME}")
except FileNotFoundError:
    print("⚠ Model not found — run Steps 1-10 first."); MODEL=None
    MODEL_NAME="Not loaded"; METRICS={"test_accuracy":0,"f1":0,"precision":0,"recall":0}
    POS_WORDS=set(); NEG_WORDS=set()

# ── NLP helpers ───────────────────────────────────────────────────────────────

_PRONOUNS    = {"i","me","my","you","your"}
_NEGATIONS   = {"not","never","neither","nor","nobody","nothing","nowhere"}
_INTENSIFIERS= {"very","really","absolutely","extremely","totally","completely","highly"}

def preprocess(text):
    text=re.sub(r"<[^>]+>"," ",text)
    for p,r in [("n't"," not"),("'re"," are"),("'s"," is"),("'d"," would"),("'ll"," will"),("'ve"," have"),("'m"," am")]:
        text=text.replace(p,r)
    text=text.lower(); text=re.sub(r"[^a-z0-9!'? ]"," ",text)
    return re.sub(r"\s+"," ",text).strip()

def extract_features(review):
    tl=review.lower(); tokens=re.findall(r"[a-z']+",tl); ts=set(tokens)
    pc=sum(1 for t in tokens if t in POS_WORDS); nc=sum(1 for t in tokens if t in NEG_WORDS)
    return [pc,nc,1 if "no" in ts else 0,sum(1 for t in tokens if t in _PRONOUNS),
            1 if "!" in review else 0,math.log(max(len(review),1)),
            1 if any(w in ts for w in _NEGATIONS) else 0,
            sum(1 for t in tokens if t in _INTENSIFIERS),
            review.count("!"),review.count("?"),
            sum(1 for c in review if c.isupper())/max(len(review),1),
            (pc-nc)/max(pc+nc,1),
            sum(len(t) for t in tokens)/max(len(tokens),1),
            len(set(tokens))/max(len(tokens),1)]

def predict_sentiment(text):
    if MODEL is None: return "MODEL_NOT_LOADED",None,{}
    clean=preprocess(text)
    hc=np.array([extract_features(clean)])
    X=np.hstack([SCALER.transform(hc),TFIDF.transform([clean])])
    label=int(MODEL.predict(X)[0])
    conf=None
    if hasattr(MODEL,"predict_proba"):
        p=float(MODEL.predict_proba(X)[0]); conf=p if label==1 else 1-p
    tokens=re.findall(r"[a-z']+",clean); ts=set(tokens)
    signals={
        "pos_words_hit":sum(1 for t in tokens if t in POS_WORDS),
        "neg_words_hit":sum(1 for t in tokens if t in NEG_WORDS),
        "has_negation":any(w in ts for w in _NEGATIONS),
        "has_intensifier":any(t in ts for t in _INTENSIFIERS),
        "exclaim":text.count("!"),
        "word_count":len(tokens),
    }
    return ("POSITIVE" if label==1 else "NEGATIVE"),conf,signals

# ── HTML template ─────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>SentimentIQ — AI Review Analyzer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,700&family=Plus+Jakarta+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --ink:#0a0a0f;
  --surface:rgba(255,255,255,0.035);
  --border:rgba(255,255,255,0.07);
  --border-hi:rgba(192,132,252,0.4);
  --text:#f0eff8;
  --muted:rgba(240,239,248,0.38);
  --hint:rgba(240,239,248,0.18);
  --acc:#c084fc;
  --acc-dim:rgba(192,132,252,0.12);
  --pos:#34d399;
  --pos-dim:rgba(52,211,153,0.09);
  --neg:#f87171;
  --neg-dim:rgba(248,113,113,0.09);
  --r:14px;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:'Plus Jakarta Sans',sans-serif;
  font-weight:400;
  background:var(--ink);
  color:var(--text);
  min-height:100vh;
  overflow-x:hidden;
}

/* atmospheric glow */
body::before{
  content:'';position:fixed;inset:0;z-index:-1;pointer-events:none;
  background:
    radial-gradient(ellipse 55% 45% at 15% 15%,rgba(192,132,252,0.08) 0%,transparent 65%),
    radial-gradient(ellipse 45% 55% at 85% 85%,rgba(99,102,241,0.07) 0%,transparent 65%),
    radial-gradient(ellipse 35% 35% at 50% 50%,rgba(52,211,153,0.04) 0%,transparent 70%);
}

.page{max-width:720px;margin:0 auto;padding:2rem 1.5rem 5rem}

/* ── Top bar ── */
.top-bar{
  display:flex;align-items:center;justify-content:space-between;
  padding-bottom:1.5rem;margin-bottom:3rem;
  border-bottom:1px solid var(--border);
}
.brand{display:flex;align-items:center;gap:10px}
.brand-pulse{
  width:10px;height:10px;border-radius:50%;background:var(--acc);
  box-shadow:0 0 0 0 rgba(192,132,252,0.5);
  animation:pulse 2.4s ease-in-out infinite;
}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(192,132,252,0.5)} 50%{box-shadow:0 0 0 6px rgba(192,132,252,0)}}
.brand-name{
  font-family:'Playfair Display',serif;font-size:1.15rem;
  letter-spacing:0.02em;color:var(--text);
}
.status-pill{
  font-size:0.65rem;font-weight:600;letter-spacing:0.14em;text-transform:uppercase;
  padding:5px 14px;border-radius:99px;
  border:1px solid rgba(192,132,252,0.3);color:var(--acc);background:var(--acc-dim);
}

/* ── Hero ── */
.hero{margin-bottom:2.5rem;animation:slideUp 0.6s ease both}
.hero-tag{
  font-size:0.65rem;font-weight:600;letter-spacing:0.18em;text-transform:uppercase;
  color:var(--acc);margin-bottom:1rem;display:block;
}
.hero h1{
  font-family:'Playfair Display',serif;
  font-size:clamp(2rem,5.5vw,2.9rem);font-weight:900;
  line-height:1.1;letter-spacing:-0.025em;margin-bottom:0.9rem;
}
.hero h1 em{font-style:italic;color:var(--acc)}
.hero p{
  font-size:0.88rem;font-weight:300;color:var(--muted);
  line-height:1.75;max-width:500px;
}

/* ── Metrics row ── */
.metrics{
  display:grid;grid-template-columns:repeat(4,1fr);gap:10px;
  margin-bottom:2rem;animation:slideUp 0.6s ease 0.08s both;
}
.m-card{
  background:var(--surface);border:1px solid var(--border);
  border-radius:var(--r);padding:1rem 0.75rem;text-align:center;
  transition:border-color 0.25s,transform 0.2s;
}
.m-card:hover{border-color:rgba(192,132,252,0.25);transform:translateY(-2px)}
.m-label{
  font-size:0.6rem;font-weight:600;letter-spacing:0.14em;
  text-transform:uppercase;color:var(--hint);margin-bottom:0.5rem;
}
.m-val{
  font-family:'Playfair Display',serif;font-size:1.4rem;
  font-weight:700;color:var(--acc);
}

/* ── Cards ── */
.card{
  background:var(--surface);border:1px solid var(--border);
  border-radius:18px;padding:1.6rem;margin-bottom:1.1rem;
  animation:slideUp 0.6s ease 0.12s both;
  transition:border-color 0.3s;
}
.card:focus-within{border-color:var(--border-hi)}

.field-label{
  font-size:0.6rem;font-weight:600;letter-spacing:0.14em;
  text-transform:uppercase;color:var(--hint);
  display:flex;justify-content:space-between;align-items:center;
  margin-bottom:0.9rem;
}
.char-ct{font-size:0.65rem;color:var(--hint);transition:color 0.2s;font-weight:400;letter-spacing:0}
.char-ct.warn{color:var(--neg)}

textarea{
  width:100%;background:rgba(0,0,0,0.4);border:1px solid var(--border);
  border-radius:10px;color:var(--text);font-family:'Plus Jakarta Sans',sans-serif;
  font-size:0.92rem;font-weight:300;line-height:1.7;padding:1rem 1.1rem;
  resize:vertical;min-height:130px;outline:none;
  transition:border-color 0.25s,box-shadow 0.25s;
}
textarea:focus{border-color:var(--border-hi);box-shadow:0 0 0 3px rgba(192,132,252,0.1)}
textarea::placeholder{color:rgba(240,239,248,0.14)}

.chips-label{
  font-size:0.58rem;font-weight:600;letter-spacing:0.14em;
  text-transform:uppercase;color:var(--hint);display:block;margin:1rem 0 0.6rem;
}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:1.3rem}
.chip{
  padding:5px 14px;border-radius:99px;border:1px solid var(--border);
  font-size:0.75rem;color:var(--muted);cursor:pointer;font-family:inherit;
  transition:all 0.2s;background:rgba(0,0,0,0.2);user-select:none;
}
.chip:hover{transform:translateY(-1px)}
.chip.pos:hover{border-color:rgba(52,211,153,0.4);color:var(--pos);background:var(--pos-dim)}
.chip.neg:hover{border-color:rgba(248,113,113,0.4);color:var(--neg);background:var(--neg-dim)}

/* ── Analyze button ── */
.btn-wrap{position:relative;overflow:hidden;border-radius:11px}
.btn{
  width:100%;padding:0.95rem 1.5rem;
  background:linear-gradient(135deg,#7c3aed 0%,#6d28d9 100%);
  border:none;border-radius:11px;color:#fff;
  font-family:'Plus Jakarta Sans',sans-serif;font-size:0.82rem;
  font-weight:600;letter-spacing:0.1em;text-transform:uppercase;
  cursor:pointer;transition:opacity 0.2s,transform 0.15s,box-shadow 0.25s;
  box-shadow:0 4px 22px rgba(109,40,217,0.4);
  display:flex;align-items:center;justify-content:center;gap:8px;
}
.btn::after{
  content:'';position:absolute;inset:0;
  background:linear-gradient(135deg,transparent,rgba(255,255,255,0.1),transparent);
  transform:translateX(-100%);transition:transform 0.55s;pointer-events:none;
}
.btn:hover::after{transform:translateX(100%)}
.btn:hover{opacity:0.91;box-shadow:0 6px 30px rgba(109,40,217,0.55)}
.btn:active{transform:scale(0.988)}
.btn:disabled{opacity:0.4;cursor:not-allowed}
.btn kbd{
  font-size:0.6rem;opacity:0.55;font-family:inherit;font-weight:400;
  border:1px solid rgba(255,255,255,0.3);border-radius:4px;padding:1px 5px;
}

/* ── Spinner ── */
.spin{
  display:inline-block;width:14px;height:14px;
  border:2px solid rgba(255,255,255,0.25);border-top-color:#fff;
  border-radius:50%;animation:rotate 0.65s linear infinite;
}
@keyframes rotate{to{transform:rotate(360deg)}}

/* ── Result card ── */
.result-card{
  display:none;
  background:var(--surface);border:1px solid var(--border);
  border-radius:18px;padding:1.6rem;margin-bottom:1.1rem;
  animation:revealUp 0.5s cubic-bezier(0.16,1,0.3,1) both;
}
@keyframes revealUp{from{opacity:0;transform:translateY(18px) scale(0.97)} to{opacity:1;transform:none}}

.r-top{display:flex;align-items:flex-start;gap:1.1rem;margin-bottom:1.5rem}
.r-icon{
  width:58px;height:58px;border-radius:14px;
  display:flex;align-items:center;justify-content:center;
  font-size:1.7rem;flex-shrink:0;border:1px solid;
  animation:iconPop 0.5s cubic-bezier(0.34,1.56,0.64,1) 0.1s both;
}
@keyframes iconPop{from{transform:scale(0.2) rotate(-15deg);opacity:0} to{transform:none;opacity:1}}
.r-icon.pos{background:var(--pos-dim);border-color:rgba(52,211,153,0.2)}
.r-icon.neg{background:var(--neg-dim);border-color:rgba(248,113,113,0.2)}

.r-label{
  font-family:'Playfair Display',serif;font-size:2rem;
  font-weight:900;line-height:1;letter-spacing:-0.02em;margin-bottom:0.3rem;
}
.r-label.pos{color:var(--pos)} .r-label.neg{color:var(--neg)}
.r-sub{font-size:0.78rem;color:var(--muted);font-weight:300}

/* confidence */
.conf-row{
  display:flex;justify-content:space-between;align-items:center;
  font-size:0.6rem;font-weight:600;letter-spacing:0.13em;text-transform:uppercase;
  color:var(--hint);margin-bottom:0.5rem;
}
.conf-pct{font-size:0.82rem;font-weight:600;letter-spacing:0}
.conf-pct.pos{color:var(--pos)} .conf-pct.neg{color:var(--neg)}
.conf-track{height:3px;background:rgba(255,255,255,0.06);border-radius:99px;overflow:hidden;margin-bottom:1.3rem}
.conf-fill{height:100%;border-radius:99px;width:0%;transition:width 0.9s cubic-bezier(0.22,1,0.36,1)}
.conf-fill.pos{background:linear-gradient(90deg,#059669,var(--pos))}
.conf-fill.neg{background:linear-gradient(90deg,#b91c1c,var(--neg))}

/* tags */
.tags{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:1.3rem}
.tag{font-size:0.68rem;font-weight:500;padding:4px 12px;border-radius:99px;border:1px solid;letter-spacing:0.03em}
.tag.pos{color:var(--pos);border-color:rgba(52,211,153,0.3);background:var(--pos-dim)}
.tag.neg{color:var(--neg);border-color:rgba(248,113,113,0.3);background:var(--neg-dim)}
.tag.neu{color:var(--muted);border-color:rgba(255,255,255,0.1);background:rgba(255,255,255,0.04)}

/* quote */
.quote{
  font-size:0.83rem;font-weight:300;font-style:italic;color:var(--muted);
  border-left:2px solid rgba(192,132,252,0.35);
  padding-left:0.9rem;line-height:1.7;
}

/* pos/neg word bar */
.word-bar{
  display:flex;align-items:center;gap:10px;
  margin-top:1.3rem;padding-top:1.3rem;
  border-top:1px solid var(--border);
}
.wb-label{font-size:0.6rem;font-weight:600;letter-spacing:0.12em;text-transform:uppercase;color:var(--hint);white-space:nowrap}
.wb-track{flex:1;height:4px;background:rgba(248,113,113,0.2);border-radius:99px;position:relative;overflow:hidden}
.wb-fill{position:absolute;top:0;left:0;bottom:0;background:var(--pos);border-radius:99px;transition:width 0.95s cubic-bezier(0.22,1,0.36,1)}
.wb-nums{font-size:0.72rem;color:var(--muted);white-space:nowrap;display:flex;gap:4px;align-items:center}
.wb-pos{color:var(--pos);font-weight:500} .wb-neg{color:var(--neg);font-weight:500}

/* ── History ── */
.history{display:none;animation:slideUp 0.4s ease both}
.section-head{
  font-size:0.6rem;font-weight:600;letter-spacing:0.14em;text-transform:uppercase;
  color:var(--hint);margin-bottom:0.75rem;
  display:flex;justify-content:space-between;align-items:center;
}
.btn-clear{
  background:none;border:1px solid var(--border);border-radius:7px;
  color:var(--hint);font-size:0.65rem;font-family:inherit;
  padding:3px 10px;cursor:pointer;transition:all 0.2s;font-weight:500;letter-spacing:0.06em;
  text-transform:uppercase;
}
.btn-clear:hover{border-color:rgba(255,255,255,0.2);color:var(--muted)}

.h-list{display:flex;flex-direction:column;gap:8px}
.h-item{
  background:var(--surface);border:1px solid var(--border);border-radius:10px;
  padding:0.7rem 1rem;display:flex;justify-content:space-between;
  align-items:center;gap:1rem;
  animation:slideUp 0.3s ease both;transition:border-color 0.2s;
}
.h-item:hover{border-color:rgba(255,255,255,0.12)}
.h-text{font-size:0.8rem;color:var(--muted);font-weight:300;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h-badge{font-size:0.62rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;padding:3px 11px;border-radius:99px;flex-shrink:0}
.h-badge.pos{background:var(--pos-dim);color:var(--pos)}
.h-badge.neg{background:var(--neg-dim);color:var(--neg)}

/* ── Footer ── */
.footer{
  text-align:center;margin-top:3.5rem;padding-top:2rem;
  border-top:1px solid var(--border);
  font-size:0.68rem;color:var(--hint);line-height:2.1;font-weight:300;letter-spacing:0.03em;
}

/* ── Toast ── */
.toast{
  position:fixed;bottom:1.5rem;left:50%;
  transform:translateX(-50%) translateY(80px);
  background:rgba(239,68,68,0.92);color:#fff;
  padding:0.7rem 1.5rem;border-radius:9px;font-size:0.82rem;font-weight:500;
  backdrop-filter:blur(8px);z-index:100;
  transition:transform 0.35s cubic-bezier(0.22,1,0.36,1);
  white-space:nowrap;
}
.toast.show{transform:translateX(-50%) translateY(0)}

/* ── Animations ── */
@keyframes slideUp{from{opacity:0;transform:translateY(16px)} to{opacity:1;transform:none}}

/* ── Responsive ── */
@media(max-width:500px){
  .metrics{grid-template-columns:repeat(2,1fr)}
  .hero h1{font-size:2rem}
  .page{padding:1.5rem 1rem 4rem}
}
</style>
</head>
<body>
<div class="page">

  <!-- Top bar -->
  <div class="top-bar">
    <div class="brand">
      <div class="brand-pulse"></div>
      <span class="brand-name">SentimentIQ</span>
    </div>
    <div class="status-pill">Model Active</div>
  </div>

  <!-- Hero -->
  <div class="hero">
    <span class="hero-tag">NLP · M-DAS Project 2</span>
    <h1>Understand what<br>words <em>really mean</em></h1>
    <p>AI-powered sentiment analysis built from scratch — no sklearn, just pure mathematics and linguistics. Powered by {{ model_name }}.</p>
  </div>

  <!-- Metrics -->
  <div class="metrics">
    <div class="m-card"><div class="m-label">Accuracy</div><div class="m-val">{{ acc }}%</div></div>
    <div class="m-card"><div class="m-label">F1 Score</div><div class="m-val">{{ f1 }}%</div></div>
    <div class="m-card"><div class="m-label">Precision</div><div class="m-val">{{ precision }}%</div></div>
    <div class="m-card"><div class="m-label">Recall</div><div class="m-val">{{ recall }}%</div></div>
  </div>

  <!-- Input -->
  <div class="card">
    <div class="field-label">
      <span>Text to analyze</span>
      <span class="char-ct" id="cc">0 / 1000</span>
    </div>
    <textarea id="txt" maxlength="1000" placeholder="Paste a product review, movie comment, tweet — anything with an opinion…"></textarea>

    <span class="chips-label">Quick examples</span>
    <div class="chips">
      <span class="chip pos" data-t="This product is absolutely fantastic! Best purchase I've ever made.">⭐ Great product</span>
      <span class="chip neg" data-t="Terrible quality. Broke after two days. Complete waste of money.">💀 Terrible quality</span>
      <span class="chip pos" data-t="I really loved the storyline — very moving and beautifully written.">📖 Loved the story</span>
      <span class="chip neg" data-t="The service was not what I expected. Nobody helped and I waited forever.">😤 Bad service</span>
      <span class="chip pos" data-t="Extremely professional staff and the results were beyond my expectations!">🏆 Exceeded expectations</span>
      <span class="chip neg" data-t="Don't bother. The plot makes no sense and the acting was absolutely awful.">🎬 Awful film</span>
    </div>

    <div class="btn-wrap">
      <button class="btn" id="btn" onclick="analyze()">
        <span id="btn-content">Analyze Sentiment</span>
        <kbd>⌘ Enter</kbd>
      </button>
    </div>
  </div>

  <!-- Result (hidden until prediction) -->
  <div class="result-card" id="result"></div>

  <!-- History -->
  <div class="history" id="hist">
    <div class="section-head">
      <span>Recent predictions</span>
      <button class="btn-clear" onclick="clearHist()">Clear</button>
    </div>
    <div class="h-list" id="hlist"></div>
  </div>

  <!-- Footer -->
  <div class="footer">
    NLP Mini Project 2 · M-DAS Assignment<br>
    Flask + NumPy · 14 hand-crafted features + 3,000-token TF-IDF<br>
    Logistic Regression · Naïve Bayes · Decision Tree · Random Forest · KNN
  </div>
</div>

<!-- Toast -->
<div class="toast" id="toast"></div>

<script>
const history=[];

/* char count */
document.getElementById('txt').addEventListener('input',function(){
  const n=this.value.length,el=document.getElementById('cc');
  el.textContent=`${n} / 1000`;el.classList.toggle('warn',n>850);
});

/* example chips */
document.querySelectorAll('.chip').forEach(c=>c.addEventListener('click',()=>{
  const ta=document.getElementById('txt');
  ta.value=c.dataset.t;ta.dispatchEvent(new Event('input'));ta.focus();
}));

/* keyboard shortcut */
document.getElementById('txt').addEventListener('keydown',e=>{
  if((e.ctrlKey||e.metaKey)&&e.key==='Enter')analyze();
});

function toast(msg){
  const t=document.getElementById('toast');t.textContent=msg;t.classList.add('show');
  setTimeout(()=>t.classList.remove('show'),3400);
}

async function analyze(){
  const text=document.getElementById('txt').value.trim();
  if(!text){toast('Please enter some text first.');return;}
  const btn=document.getElementById('btn'),bc=document.getElementById('btn-content');
  btn.disabled=true;bc.innerHTML='<span class="spin"></span> Analyzing…';
  try{
    const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
    if(!res.ok)throw new Error(`Server ${res.status}`);
    const d=await res.json();if(d.error)throw new Error(d.error);
    render(d,text);
  }catch(e){toast(e.message||'Server error');}
  finally{btn.disabled=false;bc.innerHTML='Analyze Sentiment <kbd>⌘ Enter</kbd>';}
}

function render(data,text){
  const isP=data.sentiment==='POSITIVE',cls=isP?'pos':'neg';
  const em=isP?'😊':'😞',label=isP?'Positive':'Negative';
  const conf=data.confidence!=null?Math.round(data.confidence*100):null;
  const cStr=conf!=null?`${conf}%`:'N/A';
  const s=data.signals||{};
  const posW=s.pos_words_hit||0,negW=s.neg_words_hit||0;
  const tot=posW+negW||1,pr=Math.round(posW/tot*100);
  const tags=buildTags(text,isP,s);

  const el=document.getElementById('result');
  el.style.display='block';
  el.innerHTML=`
    <div class="r-top">
      <div class="r-icon ${cls}">${em}</div>
      <div>
        <div class="r-label ${cls}">${label}</div>
        <div class="r-sub">Confidence: <strong>${cStr}</strong> &middot; ${s.word_count||'?'} words analyzed</div>
      </div>
    </div>
    ${conf!=null?`
    <div class="conf-row"><span>Confidence Score</span><span class="conf-pct ${cls}">${cStr}</span></div>
    <div class="conf-track"><div class="conf-fill ${cls}" id="cf" style="width:0%"></div></div>`:''}
    <div class="tags">${tags}</div>
    <div class="quote">"${text.length>160?text.slice(0,157)+'…':text}"</div>
    <div class="word-bar">
      <span class="wb-label">+/− words</span>
      <div class="wb-track"><div class="wb-fill" id="wbf" style="width:0%"></div></div>
      <div class="wb-nums"><span class="wb-pos">+${posW}</span><span>/</span><span class="wb-neg">-${negW}</span></div>
    </div>
  `;
  requestAnimationFrame(()=>{
    if(conf!=null)setTimeout(()=>{document.getElementById('cf').style.width=conf+'%'},80);
    setTimeout(()=>{document.getElementById('wbf').style.width=pr+'%'},120);
  });
  addHist(text,label,cls,cStr);
}

function buildTags(text,isP,s){
  const t=[];
  if(s.pos_words_hit>0)t.push({l:`${s.pos_words_hit} positive word${s.pos_words_hit>1?'s':''}`,c:'pos'});
  if(s.neg_words_hit>0)t.push({l:`${s.neg_words_hit} negative word${s.neg_words_hit>1?'s':''}`,c:'neg'});
  if(s.has_negation)t.push({l:'Negation detected',c:'neg'});
  if(s.has_intensifier)t.push({l:'Intensifier',c:isP?'pos':'neg'});
  if(s.exclaim>0)t.push({l:`${s.exclaim} exclamation${s.exclaim>1?'s':''}`,c:isP?'pos':'neg'});
  if(s.word_count>50)t.push({l:'Detailed review',c:'neu'});
  if(s.word_count<8)t.push({l:'Brief input',c:'neu'});
  t.push({l:isP?'Positive tone':'Negative tone',c:isP?'pos':'neg'});
  return t.map(x=>`<span class="tag ${x.c}">${x.l}</span>`).join('');
}

function addHist(text,label,cls,conf){
  history.unshift({text:text.length>62?text.slice(0,59)+'…':text,label,cls});
  if(history.length>6)history.pop();
  document.getElementById('hist').style.display='block';
  document.getElementById('hlist').innerHTML=history.map(h=>`
    <div class="h-item">
      <span class="h-text">${h.text}</span>
      <span class="h-badge ${h.cls}">${h.label}</span>
    </div>`).join('');
}

function clearHist(){
  history.length=0;
  document.getElementById('hist').style.display='none';
}
</script>
</body>
</html>"""

# ── Flask app ─────────────────────────────────────────────────────────────────

app = Flask(__name__)

@app.route("/")
def index():
    return render_template_string(HTML,
        model_name=MODEL_NAME,
        acc=f"{METRICS['test_accuracy']*100:.2f}",
        f1=f"{METRICS['f1']*100:.2f}",
        precision=f"{METRICS['precision']*100:.2f}",
        recall=f"{METRICS['recall']*100:.2f}",
    )

@app.route("/predict",methods=["POST"])
def predict_endpoint():
    if not request.is_json: return jsonify({"error":"Content-Type must be application/json"}),415
    payload=request.get_json(silent=True) or {}
    text=str(payload.get("text","")).strip()
    if not text: return jsonify({"error":"empty input"}),400
    if len(text)>5000: return jsonify({"error":"text too long"}),400
    sentiment,confidence,signals=predict_sentiment(text)
    return jsonify({"sentiment":sentiment,"confidence":round(confidence,4) if confidence else None,"text":text[:200],"signals":signals})

@app.route("/health")
def health():
    return jsonify({"status":"ok","model":MODEL_NAME,"model_loaded":MODEL is not None})

if __name__=="__main__":
    port=int(os.environ.get("PORT",5000))
    debug=os.environ.get("DEBUG","true").lower()=="true"
    print(f"\n{'─'*48}\n  SentimentIQ · {MODEL_NAME}")
    print(f"  Accuracy : {METRICS['test_accuracy']*100:.2f}%  |  F1: {METRICS['f1']*100:.2f}%")
    print(f"  → http://localhost:{port}\n{'─'*48}\n")
    app.run(debug=debug,port=port,host="0.0.0.0")