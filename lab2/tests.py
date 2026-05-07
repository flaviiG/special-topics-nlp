import math
from engine import Value


# ---------------------------------------------------------------------------
#   y = (a*b + c) * tanh(d)
#   a=2.0, b=-3.0, c=10.0, d=0.5
# ---------------------------------------------------------------------------

def test_worked_example():
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = Value(0.5)

    m = a * b        # -6.0
    n = m + c        # 4.0
    t = d.tanh()     # tanh(0.5) ≈ 0.462117
    y = n * t        # 4.0 * 0.462117 ≈ 1.848468

    y.backward()

    t_val = math.tanh(0.5)   # ≈ 0.462117

    # forward values
    assert abs(y.data - n.data * t_val) < 1e-6,   f"y.data  wrong: {y.data}"

    # backward values
    # y = n*t  →  n.grad = t,  t.grad = n=4
    assert abs(n.grad - t_val) < 1e-6,          f"n.grad  wrong: {n.grad}"
    assert abs(t.grad - n.data) < 1e-6,            f"t.grad  wrong: {t.grad}"
    # t = tanh(d)  →  d.grad = t.grad * (1-t^2)
    expected_d = t.grad * (1 - t_val ** 2)
    assert abs(d.grad - expected_d) < 1e-6,     f"d.grad  wrong: {d.grad}"
    # n = m+c  →  m.grad = c.grad = n.grad
    assert abs(m.grad - t_val) < 1e-6,          f"m.grad  wrong: {m.grad}"
    assert abs(c.grad - t_val) < 1e-6,          f"c.grad  wrong: {c.grad}"
    # m = a*b  →  a.grad = m.grad*b,  b.grad = m.grad*a
    assert abs(a.grad - t_val * b.data) < 1e-6, f"a.grad  wrong: {a.grad}"
    assert abs(b.grad - t_val * a.data) < 1e-6,    f"b.grad  wrong: {b.grad}"

    print("test_worked_example              PASSED")
    print(f"  y={y.data:.6f}")
    print(f"  a.grad={a.grad:.6f}  b.grad={b.grad:.6f}")
    print(f"  c.grad={c.grad:.6f}  d.grad={d.grad:.6f}")


if __name__ == "__main__":
    print("=== Lab 2: Tiny Autodiff Engine ===\n")
    test_worked_example()
    print()
    print("\nAll tests passed!")
