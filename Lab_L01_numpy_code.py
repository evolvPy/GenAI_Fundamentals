# Lab L1 - NumPy for AI (tested: Python 3.13, NumPy 2.5)
import numpy as np
rng = np.random.default_rng(0)                 # 1. reproducible randomness (new Generator API)

x = np.array([[1., 2., 3.], [4., 5., 6.]])     # 2. arrays, shape, dtype
print("1) shape", x.shape, "dtype", x.dtype, "ndim", x.ndim)

print("2) column means", x.mean(axis=0), "row sums", x.sum(axis=1))  # 3. axis

bias = np.array([10., 20., 30.])               # 4. broadcasting: (2,3) + (3,)
print("3) broadcast\n", x + bias)

W = rng.normal(size=(3, 4))                    # 5. matrix multiply = a neural layer
h = x @ W
print("4) (2,3) @ (3,4) ->", h.shape)

def softmax(z, axis=-1):                       # 6. stable softmax
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
logits = np.array([2.0, 1.0, 0.1])
print("5) softmax", softmax(logits).round(3), "sum", softmax(logits).sum())
print("   overflow-safe:", softmax(np.array([1000., 999.])).round(3))

def cosine(a, b):                              # 7. cosine similarity (embeddings, RAG)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
cat, kitten, car = np.array([.9, .8, .1]), np.array([.85, .75, .2]), np.array([.1, .2, .9])
print(f"6) cos(cat,kitten)={cosine(cat,kitten):.3f}  cos(cat,car)={cosine(cat,car):.3f}")

E = rng.normal(size=(1000, 64))                # 8. vectorized search vs. a Python loop
q = rng.normal(size=64)
En = E / np.linalg.norm(E, axis=1, keepdims=True)
scores = En @ (q / np.linalg.norm(q))
top3 = np.argsort(-scores)[:3]
print("7) top-3 ids", top3, "scores", scores[top3].round(3))

mask = np.triu(np.ones((4, 4), dtype=bool), k=1)   # 9. causal mask (Transformers)
att = np.where(mask, -np.inf, rng.normal(size=(4, 4)))
print("8) causal attention rows sum to 1:", softmax(att).sum(axis=1).round(3))

# 10. Spot the Bug: shapes that broadcast silently
a = np.array([1., 2., 3.])          # shape (3,)
b = np.array([[1.], [2.], [3.]])    # shape (3,1)
print("9) a - b has shape", (a - b).shape, "<- (3,3), not (3,)! use b.ravel()")
print("   fixed:", (a - b.ravel()))

y_true, p = np.array([1, 0, 1]), np.array([0.9, 0.2, 0.6])   # 11. cross-entropy
bce = -np.mean(y_true*np.log(p) + (1-y_true)*np.log(1-p))
print(f"10) binary cross-entropy = {bce:.4f}")
