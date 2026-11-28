"""50-hidden-layer NumPy MLP; trains exclusively on closed-signal labels."""
import numpy as np


class DeepSignalModel:
    def __init__(self,input_size,layers=50,width=16,seed=7,learning_rate=.0002):
        self.input_size=int(input_size)
        self.layers=int(layers)
        self.width=int(width)
        self.lr=learning_rate
        self.mu=np.zeros((1,self.input_size),dtype=np.float32)
        self.sd=np.ones((1,self.input_size),dtype=np.float32)
        rng=np.random.default_rng(seed)
        dims=[self.input_size]+[self.width]*self.layers+[1]
        self.w=[rng.normal(0,np.sqrt(2/max(dims[i],1)),(dims[i],dims[i+1])).astype(np.float32) for i in range(len(dims)-1)]
        self.b=[np.zeros((1,dims[i+1]),np.float32) for i in range(len(dims)-1)]

    def _fit_vector(self,x):
        raw=np.asarray(x,dtype=np.float32).reshape(-1)
        fitted=np.zeros(self.input_size,dtype=np.float32)
        fitted[:min(len(raw),self.input_size)]=raw[:self.input_size]
        return fitted.reshape(1,-1)

    def predict(self,x):
        a=self._fit_vector(x)
        a=np.clip((a-self.mu)/(self.sd+1e-5),-8,8)
        for w,b in zip(self.w[:-1],self.b[:-1]):
            a=np.tanh(a@w+b)
        z=a@self.w[-1]+self.b[-1]
        return float(1/(1+np.exp(-np.clip(z[0,0],-30,30))))

    def state_dict(self):
        return {
            "input_size":self.input_size,"layers":self.layers,"width":self.width,
            "learning_rate":self.lr,"mean":self.mu.tolist(),"scale":self.sd.tolist(),
            "weights":[w.tolist() for w in self.w],
            "biases":[b.tolist() for b in self.b],
        }

    def load_state_dict(self,state):
        try:
            if int(state.get("input_size",-1))!=self.input_size:
                return False
            weights=[np.asarray(x,dtype=np.float32) for x in state["weights"]]
            biases=[np.asarray(x,dtype=np.float32) for x in state["biases"]]
            if len(weights)!=len(self.w) or len(biases)!=len(self.b):
                return False
            if any(a.shape!=b.shape for a,b in zip(weights,self.w)):
                return False
            if any(a.shape!=b.shape for a,b in zip(biases,self.b)):
                return False
            mu=np.asarray(state.get("mean",np.zeros((1,self.input_size))),dtype=np.float32)
            sd=np.asarray(state.get("scale",np.ones((1,self.input_size))),dtype=np.float32)
            if mu.shape!=(1,self.input_size) or sd.shape!=(1,self.input_size):
                return False
            self.w=weights;self.b=biases;self.mu=mu;self.sd=sd
            return True
        except (KeyError,TypeError,ValueError):
            return False

    def train_closed_samples(self,samples,epochs=1):
        if len(samples)<2:
            return {"trained":0,"reason":"insufficient_closed_signals"}
        xs=np.zeros((len(samples),self.input_size),dtype=np.float32)
        for i,sample in enumerate(samples):
            raw=np.asarray(sample["x"],dtype=np.float32).reshape(-1)
            xs[i,:min(len(raw),self.input_size)]=raw[:self.input_size]
        ys=np.asarray([[float(s["label"])] for s in samples],np.float32)
        mu=xs.mean(0,keepdims=True)
        sd=xs.std(0,keepdims=True)
        self.mu=mu.astype(np.float32)
        self.sd=sd.astype(np.float32)
        xs=np.clip((xs-self.mu)/(self.sd+1e-5),-8,8)
        trained=0
        for _ in range(max(1,int(epochs))):
            for i in range(len(xs)):
                a=xs[i:i+1];acts=[a]
                for w,b in zip(self.w[:-1],self.b[:-1]):
                    a=np.tanh(a@w+b);acts.append(a)
                z=a@self.w[-1]+self.b[-1]
                pred=1/(1+np.exp(-np.clip(z,-30,30)))
                delta=pred-ys[i:i+1]
                gw=[None]*len(self.w);gb=[None]*len(self.b)
                gw[-1]=acts[-1].T@delta;gb[-1]=delta
                for j in range(len(self.w)-2,-1,-1):
                    delta=(delta@self.w[j+1].T)*(1-acts[j+1]**2)
                    gw[j]=acts[j].T@delta;gb[j]=delta
                for j in range(len(self.w)):
                    self.w[j]-=self.lr*np.clip(gw[j],-1,1)
                    self.b[j]-=self.lr*np.clip(gb[j],-1,1)
                trained+=1
        return {"trained":trained,"samples":len(samples)}
