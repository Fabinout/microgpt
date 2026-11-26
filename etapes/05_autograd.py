# Étape 5 — Autograd : la classe Value et backward()
import os       # os.path.exists
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle
random.seed(42)

if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")

# Autograd : un scalaire qui se souvient d'où il vient, pour appliquer la chain rule
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # valeur (forward)
        self.grad = 0                   # dérivée de la loss par rapport à ce noeud (backward)
        self._children = children       # noeuds d'entrée
        self._local_grads = local_grads # dérivées locales par rapport à chaque entrée

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# Démo : L = -log(a*b + b**2)
a, b = Value(2.0), Value(-3.0)
L = -(a * b + b**2).log()
L.backward()
print(f"L = {L.data:.4f}  dL/da = {a.grad:.4f}  dL/db = {b.grad:.4f}")

# Vérification numérique : (f(x+h) - f(x)) / h
h = 1e-6
f = lambda a, b: -math.log(a * b + b**2)
print(f"numérique : dL/da = {(f(2+h, -3) - f(2, -3)) / h:.4f}  dL/db = {(f(2, -3+h) - f(2, -3)) / h:.4f}")
