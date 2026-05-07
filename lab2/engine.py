import math


class Value:
    def __init__(self, data, _prev=()):
        self.data = float(data)
        self.grad = 0.0          # dL/d(self), filled in by backward()
        self._prev = set(_prev)  # parent nodes (inputs to the op that made this)
        self._backward = lambda: None  # fills in grads of _prev; no-op for leaves

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def _backward():
            # d(x+y)/dx = 1, d(x+y)/dy = 1
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward():
            # d(x*y)/dx = y, d(x*y)/dy = x
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))

        def _backward():
            # d(tanh(x))/dx = 1 - tanh(x)^2  (use t stored from forward)
            self.grad += (1 - t * t) * out.grad

        out._backward = _backward
        return out

    # allow  2.0 + v  and  2.0 * v
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other

    def backward(self):
        # Build topological order via DFS: append node AFTER visiting all its parents.
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for parent in v._prev:
                    build_topo(parent)
                topo.append(v)

        build_topo(self)

        # Seed the output gradient, then walk in reverse topo order.
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    def __repr__(self):
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"
