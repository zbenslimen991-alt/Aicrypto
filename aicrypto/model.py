"""50-hidden-layer NumPy MLP; accepts closed-signal samples only."""
import numpy as np

class DeepSignalModel:
    def __init__(self,input_size,layers=50,width=16,seed=7,learning_rate=.0002):
        self.lr=learning_rate;rng=np.random.default_rng(seed)
        dims=[input_size]+[width]*layers+[1]
        self.w=[rng.normal(0,np.sqrt(2/max(dims[i],1)),(dims[i],dims[i+1])).astype(np.float32) for i in range(len(dims)-1)]
        self.b=[np.zeros((1,dims[i+1]),np.float32) for i in range(len(dims)-1)]
    def predict(self,x):
        a=np.asarray(x,dtype=np.float32).reshape(1,-1)
        for w,b in zip(self.w[:-1],self.b[:-1]):a=np.tanh(a@w+b)
        z=a@self.w[-1]+self.b[-1]
        return float(1/(1+np.exp(-np.clip(z[0,0],-30,30))))
    def train_closed_samples(self,samples,epochs=1):
        if len(samples)<2:return {"trained":0,"reason":"insufficient_closed_signals"}
        xs=np.stack([np.asarray(s["x"],np.float32) for s in samples])
        ys=np.asarray([[float(s["label"])] for s in samples],np.float32)
        mu=xs.mean(0,keepdims=True);sd=xs.std(0,keepdims=True)+1e-5
        xs=np.clip((xs-mu)/sd,-8,8);trained=0
        for _ in range(epochs):
            for i in range(len(xs)):
                a=xs[i:i+1];acts=[a]
                for w,b in zip(self.w[:-1],self.b[:-1]):a=np.tanh(a@w+b);acts.append(a)
                z=a@self.w[-1]+self.b[-1];pred=1/(1+np.exp(-np.clip(z,-30,30)))
                delta=pred-ys[i:i+1];gw=[None]*len(self.w);gb=[None]*len(self.b)
                gw[-1]=acts[-1].T@delta;gb[-1]=delta
                for j in range(len(self.w)-2,-1,-1):
                    delta=(delta@self.w[j+1].T)*(1-acts[j+1]**2)
                    gw[j]=acts[j].T@delta;gb[j]=delta
                for j in range(len(self.w)):
                    self.w[j]-=self.lr*np.clip(gw[j],-1,1);self.b[j]-=self.lr*np.clip(gb[j],-1,1)
                trained+=1
        return {"trained":trained,"samples":len(samples)}
