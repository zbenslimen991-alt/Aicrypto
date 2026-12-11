"""50-hidden-layer NumPy MLP with persistent scaling and closed-signal-only training."""
import numpy as np


class DeepSignalModel:
    def __init__(self, input_size, layers=50, width=16, seed=7, learning_rate=.0002):
        self.input_size = int(input_size)
        self.layers = int(layers)
        self.width = int(width)
        self.lr = float(learning_rate)
        self.mu = np.zeros((1, self.input_size), dtype=np.float32)
        self.sd = np.ones((1, self.input_size), dtype=np.float32)
        self.scaler_count = 0
        self.scaler_m2 = np.zeros((1, self.input_size), dtype=np.float64)
        rng = np.random.default_rng(seed)
        dims = [self.input_size] + [self.width] * self.layers + [1]
        self.w = [
            rng.normal(0, np.sqrt(2 / max(dims[i], 1)), (dims[i], dims[i + 1])).astype(np.float32)
            for i in range(len(dims) - 1)
        ]
        self.b = [np.zeros((1, dims[i + 1]), np.float32) for i in range(len(dims) - 1)]

    def _fit_vector(self, x):
        raw = np.asarray(x, dtype=np.float32).reshape(-1)
        fitted = np.zeros(self.input_size, dtype=np.float32)
        fitted[:min(len(raw), self.input_size)] = raw[:self.input_size]
        return fitted.reshape(1, -1)

    def _normalize(self, x):
        return np.clip((x - self.mu) / np.maximum(self.sd, 1e-5), -8, 8)

    def _update_scaler(self, xs):
        """Merge this batch's moments with persisted moments (parallel Welford)."""
        batch_count = int(len(xs))
        if not batch_count:
            return
        batch_mean = xs.mean(axis=0, keepdims=True).astype(np.float64)
        centered = xs.astype(np.float64) - batch_mean
        batch_m2 = np.sum(centered * centered, axis=0, keepdims=True)
        if self.scaler_count == 0:
            total_mean = batch_mean
            total_m2 = batch_m2
            total_count = batch_count
        else:
            old_count = self.scaler_count
            total_count = old_count + batch_count
            old_mean = self.mu.astype(np.float64)
            delta = batch_mean - old_mean
            total_mean = old_mean + delta * (batch_count / total_count)
            total_m2 = self.scaler_m2 + batch_m2 + delta * delta * (
                old_count * batch_count / total_count
            )
        self.scaler_count = total_count
        self.mu = total_mean.astype(np.float32)
        self.scaler_m2 = total_m2
        variance = total_m2 / max(total_count, 1)
        self.sd = np.sqrt(np.maximum(variance, 1e-10)).astype(np.float32)

    def predict(self, x):
        a = self._normalize(self._fit_vector(x))
        for w, b in zip(self.w[:-1], self.b[:-1]):
            a = np.tanh(a @ w + b)
        z = a @ self.w[-1] + self.b[-1]
        return float(1 / (1 + np.exp(-np.clip(z[0, 0], -30, 30))))

    def state_dict(self):
        return {
            "input_size": self.input_size,
            "layers": self.layers,
            "width": self.width,
            "learning_rate": self.lr,
            "mean": self.mu.tolist(),
            "scale": self.sd.tolist(),
            "scaler_count": self.scaler_count,
            "scaler_m2": self.scaler_m2.tolist(),
            "weights": [w.tolist() for w in self.w],
            "biases": [b.tolist() for b in self.b],
        }

    def load_state_dict(self, state):
        try:
            if (int(state.get("input_size", -1)) != self.input_size
                    or int(state.get("layers", self.layers)) != self.layers
                    or int(state.get("width", self.width)) != self.width):
                return False
            weights = [np.asarray(x, dtype=np.float32) for x in state["weights"]]
            biases = [np.asarray(x, dtype=np.float32) for x in state["biases"]]
            if len(weights) != len(self.w) or len(biases) != len(self.b):
                return False
            if any(a.shape != b.shape or not np.isfinite(a).all()
                   for a, b in zip(weights, self.w)):
                return False
            if any(a.shape != b.shape or not np.isfinite(a).all()
                   for a, b in zip(biases, self.b)):
                return False
            mu = np.asarray(state.get("mean", np.zeros((1, self.input_size))), dtype=np.float32)
            sd = np.asarray(state.get("scale", np.ones((1, self.input_size))), dtype=np.float32)
            if (mu.shape != (1, self.input_size) or sd.shape != (1, self.input_size)
                    or not np.isfinite(mu).all() or not np.isfinite(sd).all()
                    or np.any(sd <= 0)):
                return False
            count = int(state.get("scaler_count", 0))
            if count < 0:
                return False
            # Backward compatibility: old checkpoints stored mean/scale but no sample count.
            if "scaler_m2" in state:
                m2 = np.asarray(state["scaler_m2"], dtype=np.float64)
                if m2.shape != (1, self.input_size) or not np.isfinite(m2).all() or np.any(m2 < 0):
                    return False
            else:
                count = max(count, 1)
                m2 = np.square(sd.astype(np.float64)) * count
            self.w, self.b, self.mu, self.sd = weights, biases, mu, sd
            self.scaler_count, self.scaler_m2 = count, m2
            return True
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def mutate_from_state_dict(self, state, noise_scale=0.01, seed=17):
        """Inherit overlapping Champion weights, expand dimensions safely, then apply a small genetic perturbation."""
        try:
            if not isinstance(state,dict) or int(state.get("layers",-1))!=self.layers:
                return False
            old_weights=[np.asarray(x,dtype=np.float32) for x in state["weights"]]
            old_biases=[np.asarray(x,dtype=np.float32) for x in state["biases"]]
            if len(old_weights)!=len(self.w) or len(old_biases)!=len(self.b): return False
            rng=np.random.default_rng(int(seed))
            scale=max(0.0,float(noise_scale))
            for index,(old_w,old_b,new_w,new_b) in enumerate(zip(old_weights,old_biases,self.w,self.b)):
                if old_w.ndim!=2 or old_b.ndim!=2 or old_b.shape[1]!=new_b.shape[1]: return False
                rows=min(old_w.shape[0],new_w.shape[0]); cols=min(old_w.shape[1],new_w.shape[1])
                if rows<=0 or cols<=0: return False
                new_w[:rows,:cols]=old_w[:rows,:cols]
                bias_rows=min(old_b.shape[0],new_b.shape[0])
                new_b[:bias_rows,:]=old_b[:bias_rows,:]
                inherited=new_w[:rows,:cols]
                sigma=max(float(np.std(inherited))*scale,1e-7)
                inherited += rng.normal(0.0,sigma,inherited.shape).astype(np.float32)
            old_input=int(state.get("input_size",self.input_size))
            old_mu=np.asarray(state.get("mean",np.zeros((1,old_input))),dtype=np.float32)
            old_sd=np.asarray(state.get("scale",np.ones((1,old_input))),dtype=np.float32)
            if old_mu.shape!=(1,old_input) or old_sd.shape!=(1,old_input): return False
            copied=min(old_input,self.input_size)
            self.mu[:,:copied]=old_mu[:,:copied]
            self.sd[:,:copied]=old_sd[:,:copied]
            self.scaler_count=max(0,int(state.get("scaler_count",0)))
            self.scaler_m2=np.zeros((1,self.input_size),dtype=np.float64)
            if "scaler_m2" in state:
                old_m2=np.asarray(state["scaler_m2"],dtype=np.float64)
                if old_m2.shape!=(1,old_input) or not np.isfinite(old_m2).all() or np.any(old_m2<0): return False
                self.scaler_m2[:,:copied]=old_m2[:,:copied]
            elif self.scaler_count:
                self.scaler_m2[:,:copied]=np.square(old_sd[:,:copied].astype(np.float64))*self.scaler_count
            self.sd=np.maximum(self.sd,1e-5)
            return all(np.isfinite(x).all() for x in self.w+self.b) and np.isfinite(self.mu).all() and np.isfinite(self.sd).all()
        except (KeyError,TypeError,ValueError,OverflowError):
            return False

    def train_closed_samples(self, samples, epochs=1, sample_weights=None):
        """Train on every valid closed sample with optional bounded, normalized importance weights."""
        valid = []
        for sample in samples:
            try:
                x = self._fit_vector(sample["x"])
                label = float(sample["label"])
                if np.isfinite(x).all() and np.isfinite(label) and 0.0 <= label <= 1.0:
                    valid.append((x.reshape(-1), label))
            except (KeyError, TypeError, ValueError):
                continue
        if len(valid) < 2:
            return {"trained": 0, "reason": "insufficient_valid_closed_signals",
                    "rejected": len(samples) - len(valid)}
        xs = np.asarray([item[0] for item in valid], dtype=np.float32)
        ys = np.asarray([[item[1]] for item in valid], dtype=np.float32)
        if sample_weights is None:
            weights = np.ones(len(valid), dtype=np.float32)
        else:
            supplied = np.asarray(sample_weights, dtype=np.float32).reshape(-1)
            if len(supplied) != len(valid) or not np.isfinite(supplied).all() or np.any(supplied <= 0):
                raise ValueError("sample_weights_must_be_finite_positive_and_match_valid_samples")
            weights = np.clip(supplied, 0.25, 4.0)
            weights = weights / max(float(weights.mean()), 1e-8)
        self._update_scaler(xs)
        xs = self._normalize(xs)
        trained = 0
        rng = np.random.default_rng(7)
        for _ in range(max(1, int(epochs))):
            # Shuffle sample order so each cycle does not reinforce a fixed ordering bias.
            for i in rng.permutation(len(xs)):
                a = xs[i:i + 1]
                acts = [a]
                for w, b in zip(self.w[:-1], self.b[:-1]):
                    a = np.tanh(a @ w + b)
                    acts.append(a)
                z = a @ self.w[-1] + self.b[-1]
                pred = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
                # Weighted binary cross-entropy: retain every positive/negative
                # observation while correcting class imbalance without letting a
                # small minority class dominate the gradient.
                delta = (pred - ys[i:i + 1]) * weights[i]
                gw = [None] * len(self.w)
                gb = [None] * len(self.b)
                gw[-1] = acts[-1].T @ delta
                gb[-1] = delta
                for j in range(len(self.w) - 2, -1, -1):
                    delta = (delta @ self.w[j + 1].T) * (1 - acts[j + 1] ** 2)
                    gw[j] = acts[j].T @ delta
                    gb[j] = delta
                for j in range(len(self.w)):
                    self.w[j] -= self.lr * np.clip(gw[j], -1, 1)
                    self.b[j] -= self.lr * np.clip(gb[j], -1, 1)
                trained += 1
        return {"trained": trained, "samples": len(valid),
                "rejected": len(samples) - len(valid), "scaler_samples": self.scaler_count}
