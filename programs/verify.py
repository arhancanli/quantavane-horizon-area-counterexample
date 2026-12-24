# Tests of the formulas and inequalities in "The area inequality for two horizons with a positive cosmological constant fails also
# without further minimal surfaces". Lambda = 3. Needs numpy only. Floating-point numbers at sample points: a test, not a part of the proof.
# The example: theta = 75 degrees, eps = 0.05, so C = 2 cos(theta) + 2 eps = 0.6176; the density rho of the counterweight is K (cos r - cos r0)^2.
import numpy as np

np.seterr(divide='ignore', over='ignore', invalid='ignore')  # some BLAS libraries raise false warnings; a NaN fails every check below
rng = np.random.default_rng(20261224)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)
bad = []

def check(name, ok, text=''):
    print(('  ok   ' if ok else 'FAILED ') + name + (': ' + text if text else ''))
    if not ok:
        bad.append(name)

def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def ang(x, z):  # distance on the unit sphere, accurate for small distances
    return 2 * np.arcsin(np.clip(np.linalg.norm(x - z, axis=-1) / 2, 0, 1))

def u(r):
    return np.cos(2 * r) / (2 * np.sin(r))

def du(r):
    return -2 * np.cos(r) - np.cos(2 * r) * np.cos(r) / (2 * np.sin(r) ** 2)

class Example:
    def __init__(self, th=np.radians(75.0), eps=0.05, r0=0.15, eta=0.2, delta=0.095):
        self.th, self.eps, self.r0, self.eta, self.delta = th, eps, r0, eta, delta
        assert r0 < np.pi / 2 - th and th + eta < np.pi / 2 and 2 * delta < eta <= 0.5
        self.p = np.array([np.sin(th), 0, 0, np.cos(th)])
        self.q = np.array([-np.sin(th), 0, 0, np.cos(th)])
        self.C = 2 * np.cos(th) + 2 * eps
        self.c0 = np.cos(r0)
        self.K = 1.0
        self.K = 2 * np.pi / self.weights(np.array([r0]))[0][0]

    def weights(self, r):  # the two integrals in the formula of Lemma 2, by Gauss quadrature with 16 nodes
        t, w = (NODES + 1) / 2, WEIGHTS / 2
        s = r[:, None] * t
        a = np.sum(w * self.rho(s) * np.cos(s) * 4 * np.pi * np.sin(s) ** 2, -1) * r
        s = r[:, None] + (self.r0 - r[:, None]) * t
        b = np.sum(w * self.rho(s) * u(s) * 4 * np.pi * np.sin(s) ** 2, -1) * (self.r0 - r)
        return a, b

    def uh(self, r):  # hat u for 0 < r < r0
        r = np.clip(r, 1e-6, self.r0)
        a, b = self.weights(r)
        return (u(r) * a + np.cos(r) * b) / (2 * np.pi)

    def duh(self, r):
        r = np.clip(r, 1e-6, self.r0)
        a, b = self.weights(r)
        return (du(r) * a - np.sin(r) * b) / (2 * np.pi)

    def rho(self, r):
        return np.where(r < self.r0, 4 * self.K * (np.sin((self.r0 + r) / 2) * np.sin((self.r0 - r) / 2)) ** 2, 0.0)

    def U(self, x, z):  # value, gradient and source of U_z
        d, e = ang(x, z), ang(x, -z)
        far = np.maximum(e, self.r0)
        inside = e < self.r0
        near = d < np.pi / 2  # use the smaller of the two distances, it is the accurate one
        dd = np.where(near, d, np.pi - far)
        val, der = u(dd), du(dd)
        val[inside] = self.uh(e[inside])
        der[inside] = -self.duh(e[inside])  # derivative in d = pi - e
        s = np.maximum(np.where(near, np.sin(d), np.sin(e)), 1e-12)
        grad = -(der / s)[..., None] * (z - np.cos(d)[..., None] * x)
        return val, grad, self.rho(e)

    def G(self, x):  # value, gradient, source mu without the poles
        a, ga, sa = self.U(x, self.p)
        b, gb, sb = self.U(x, -self.q)
        return a + b - self.eps, ga + gb, sa + sb + 3 * self.eps

    def log(self, d):  # chi log(1/d): value, derivative, -(Laplacian + 3)
        D = self.delta
        s = np.clip((d - D) / D, 0, 1)
        c = 1 - (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        c1 = -(30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / D
        c2 = -(60 * s - 180 * s ** 2 + 120 * s ** 3) / D ** 2
        L = -np.log(d)
        f, f1, f2 = c * L, c1 * L - c / d, c2 * L - 2 * c1 / d + c / d ** 2
        return f, f1, -(f2 + 2 * f1 / np.tan(d) + 3 * f)

    def psi(self, x, m, a):  # psi - 1, gradient of psi, -(Laplacian + 3)(psi - 1); x in H
        g, dg, src = self.G(x)
        d = ang(x, self.p)
        e, e1, es = self.log(d)
        gd = -(self.p - np.cos(d)[..., None] * x) / np.sin(d)[..., None]
        return m * g + m * m * a * e, m * dg + m * m * a * e1[..., None] * gd, m * src + m * m * a * es

def around(z, d, n):  # n points at the distances d from z, with the outward unit normals of the spheres
    v = rng.normal(size=(n, 4))
    v = unit(v - (v @ z)[:, None] * z)
    d = np.broadcast_to(d, (n,))[:, None]
    return np.cos(d) * z + np.sin(d) * v, -np.sin(d) * z + np.cos(d) * v

N = lambda f: 10 * f ** 2 + 10 * f ** 3 + 5 * f ** 4 + f ** 5
Z, WZ = np.polynomial.legendre.leggauss(200)
PH = 2 * np.pi * np.arange(400) / 400

def greatsphere(e):  # quadrature points and weights on the unit sphere orthogonal to e
    B = np.linalg.svd(e[None, :])[2][1:]
    s = np.sqrt(1 - Z ** 2)[:, None]
    y = np.stack([s * np.cos(PH), s * np.sin(PH), np.repeat(Z[:, None], 400, 1)], -1).reshape(-1, 3)
    return y @ B, np.repeat(WZ, 400) * 2 * np.pi / 400

E = Example()
A = 252.0  # the number a of Lemma 3
MASSES = (5e-7, 1e-7, 1e-8, 1e-9)  # the range in which the example is checked; m = 1e-6 is too large for this a and delta
print('A. The function G (theta = 75 degrees, C = %.4f)' % E.C)
gz, gw = np.polynomial.legendre.leggauss(60)  # not the nodes used in the class
r = E.r0 * (gz + 1) / 2
mass = np.sum(gw * E.r0 / 2 * E.rho(r) * np.cos(r) * 4 * np.pi * np.sin(r) ** 2)
check('the density is nonnegative with total weight 2 pi', E.K > 0 and abs(mass - 2 * np.pi) < 1e-9, 'difference %.1e' % (mass - 2 * np.pi))

def lap(f, x, h):  # Laplacian on the sphere = Laplacian in R^4 of the function f(x/|x|), fourth order differences
    s = -120 * f(x)
    for i in range(4):
        o = np.zeros(4)
        o[i] = h
        s = s + 16 * (f(unit(x + o)) + f(unit(x - o))) - f(unit(x + 2 * o)) - f(unit(x - 2 * o))
    return s / (12 * h * h)

x = unit(rng.normal(size=(40000, 4)))
x = np.concatenate([x, around(E.q, 0.14 * rng.random(4000), 4000)[0], around(E.p, 0.05 + 0.4 * rng.random(4000), 4000)[0]])
dist = np.minimum(ang(x, E.p), ang(x, -E.q))
edge = np.minimum(abs(ang(x, E.q) - E.r0), abs(ang(x, -E.p) - E.r0))
x = x[(dist > 0.08) & (edge > 0.01)]
g, dg, src = E.G(x)
err = np.max(abs(lap(lambda y: E.G(y)[0], x, 5e-4) + 3 * g + src) / (1 + abs(src)))
edges = abs(E.uh(np.array([E.r0]))[0] - u(E.r0)) + abs(E.duh(np.array([E.r0]))[0] - du(E.r0))
check('hat u and u have the same value and derivative at r0', edges < 1e-9, 'difference %.1e' % edges)
check('(Laplacian + 3) G = - mu, by differences', err < 1e-3, 'largest relative error %.1e' % err)
err2 = np.max(abs(lap(lambda y: E.G(y)[0], x, 5e-4) + 2 * g + src) / (1 + abs(src)))
check('control: with 2 in place of 3 this is false', err2 > 0.1)
t = unit(rng.normal(size=x.shape))
t = t - np.sum(t * x, -1)[:, None] * x
err = np.max(abs((E.G(unit(x + 1e-5 * t))[0] - E.G(unit(x - 1e-5 * t))[0]) / 2e-5 - np.sum(dg * t, -1)) / (1 + np.linalg.norm(dg, axis=1)))
check('the gradient of G, by differences', err < 1e-5, 'largest relative error %.1e' % err)
worst = 0
for k in range(12):
    e = np.array([0, 0, 0, 1.0])
    if k:
        e = unit(e + 0.05 * np.append(unit(rng.normal(size=3)), 0))
    X, W = greatsphere(e)
    worst = max(worst, abs(np.sum(W * E.G(X)[0]) + 4 * np.pi * (np.cos(E.th) * e[3] + E.eps)))
check('the integral of G over great spheres, formula (6)', worst < 1e-8, 'largest error %.1e' % worst)

print('B. The curvature')
t = 0.7
f = lambda y: (np.cosh(t) + np.sinh(t) * y[:, 3]) ** -0.5
y = unit(rng.normal(size=(2000, 4)))
err = np.max(abs(f(y) ** -5 * (-8 * lap(f, y, 3e-3) + 6 * f(y)) - 6))
check('the conformal formula gives R = 6 for a conformal image of the round metric', err < 1e-5, 'largest error %.1e' % err)

def curvature(E, m, a):
    # Smallest value of D = (left side - right side of (4)) / max(m, m^2/d^2) in each region of the proof of Lemma 3, with its place.
    # Regions: name, points x, distances d from the hole.
    n, D = 200000, E.delta
    def shell(lo, hi):
        d = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
        d[:2] = lo * (1 + 1e-12), hi * (1 - 1e-12)
        x = around(E.p, d, n)[0]
        k = x[:, 3] >= 0
        return x[k], d[k]
    ball = around(E.q, E.r0 * rng.random(n) ** (1 / 3), n)[0]
    regions = [('inside b, m/4 < d < m/2', *shell(m / 4, m / 2)), ('near b, m/2 < d < 4m', *shell(m / 2, 4 * m)),
               ('near the hole, 4m < d < delta', *shell(4 * m, D)), ('cutoff zone', *shell(D, 2 * D)),
               ('smeared pole', ball, ang(ball, E.p)), ('far region', *shell(2 * D, np.pi / 2 + E.th))]
    out = []
    for name, x, d in regions:
        phi, _, s = E.psi(x, m, a)
        q = (s - 0.75 * N(phi)) / np.maximum(m, (m / d) ** 2)
        i = np.argmin(q)
        out.append((name, q[i], d[i], np.max(abs(phi))))
    return out

near_b = lambda a, t: a - 3 / 16 * (10 + 10 * t + 5 * t * t + t ** 3)  # limit of D near the hole for m -> 0, t = m/(2d)
for m in MASSES:
    for name, q, d, big in curvature(E, m, A):
        check('R > 6, m = %.0e, %s' % (m, name), q > 0 and big <= 3, 'smallest D = %.4f at d = %.3e = %.3g m; largest |phi| = %.3f' % (q, d, d / m, big))
six = curvature(E, 1e-7, 6.0)
print('  with a = 6 in place of 252: smallest D = %.4f at d = %.3f m; the limit formula gives %.4f' % (six[0][1], six[0][2] / 1e-7, near_b(6, 2)))
check('control: a = 6 is too small at d = m/4, as the limit formula says', six[0][1] < 0 and abs(six[0][1] - near_b(6, 2)) < 1e-2 and abs(six[0][2] / 1e-7 - 0.25) < 1e-3)
check('a = 6 would do for d >= m/2', six[1][1] > 0 and abs(near_b(6, 1) - 1.125) < 1e-12, 'smallest D near b = %.4f, limit formula %.4f' % (six[1][1], min(near_b(6, 1), 6)))
check('control: a = 0 fails near b', curvature(E, 1e-7, 0.0)[1][1] < 0)
big = [name for name, q, d, _ in curvature(E, 1e-6, A) if q <= 0]
check('control: with m = 1e-6 the curvature condition fails, only in the cutoff zone', big == ['cutoff zone'])

print('C. The areas')
XC, WC = greatsphere(np.array([0, 0, 0, 1.0]))

def area_c_defect(E, m):
    h = m * E.G(XC)[0]
    return np.sum(WC * (4 * h + 6 * h ** 2 + 4 * h ** 3 + h ** 4))

z1, w1 = np.polynomial.legendre.leggauss(40)
s1 = np.sqrt(1 - z1 ** 2)
PL = np.stack([np.polynomial.legendre.legval(z1, np.eye(5)[k]) for k in range(5)])
DL = np.stack([np.polynomial.legendre.legval(z1, np.polynomial.legendre.legder(np.eye(5)[k])) if k else 0 * z1 for k in range(5)])

def area_b(E, m, a):  # surfaces of revolution d = m R(alpha) around p; Newton's method; area / m^2 and the second derivatives
    t1 = np.array([np.cos(E.th), 0, 0, -np.sin(E.th)])
    e2 = np.array([0, 1.0, 0, 0])
    v = z1[:, None] * t1 + s1[:, None] * e2
    def area(c):
        R = c @ PL
        d = m * R
        x = np.cos(d)[:, None] * E.p + np.sin(d)[:, None] * v
        psi = 1 + E.psi(x, m, a)[0]
        S = np.sin(d) / m
        return 2 * np.pi * np.sum(w1 * psi ** 4 * S * np.sqrt((s1 * (c @ DL)) ** 2 + S ** 2))
    c, h, I = np.array([0.5, 0, 0, 0, 0]), 1e-3, np.eye(5) * 1e-3
    for _ in range(8):
        gr = np.array([area(c + I[i]) - area(c - I[i]) for i in range(5)]) / (2 * h)
        H = np.array([[area(c + I[i] + I[j]) - area(c + I[i] - I[j]) - area(c - I[i] + I[j]) + area(c - I[i] - I[j]) for j in range(5)] for i in range(5)]) / (4 * h * h)
        c = c - np.linalg.solve(H, gr)
    return area(c), np.linalg.eigvalsh(H), c

def excess(E, m, a):
    dA = area_c_defect(E, m)
    Ab, H, c = area_b(E, m, a)
    Ac = 4 * np.pi + dA
    return Ab, H, c, dA, (Ab * m * m + dA + m * np.sqrt(Ab * Ac)) / (4 * np.pi) / (2 * m), Ab * m * m + dA

for m in MASSES:
    Ab, H, c, dA, ex, s = excess(E, m, A)
    check('m = %.0e: area of c' % m, abs(-dA / (8 * np.pi * m) - E.C) < 1e-3, '(4 pi - A_c)/(8 pi m) = %.5f, C = %.5f' % (-dA / (8 * np.pi * m), E.C))
    check('b: area and strict minimum among surfaces of revolution', abs(Ab / (16 * np.pi) - 1) < 1e-2 and H[0] > 0,
          'A_b/(16 pi m^2) = %.6f, mean radius/m = %.5f' % (Ab / (16 * np.pi), c[0]))
    check('(A) is violated', ex > 0 and abs(ex - (1 - E.C)) < 1e-2, 'excess/(2m) = %.5f, 1 - C = %.5f' % (ex, 1 - E.C))
    check('A_b + A_c < 4 pi', s < 0)
E50 = Example(th=np.radians(50.0))
check('control: at theta = 50 degrees, C = %.3f > 1, (A) holds' % E50.C, excess(E50, 1e-7, A)[4] < 0)

print('D. The second variation of c')
def harmonics(y):
    a, b, c = y.T
    o, n = 1 + 0 * a, 0 * a
    P = [(0, o, (n, n, n)), (1, a, (o, n, n)), (1, b, (n, o, n)), (1, c, (n, n, o)), (2, a * b, (b, a, n)), (2, b * c, (n, c, b)),
         (2, a * c, (c, n, a)), (2, a * a - b * b, (2 * a, -2 * b, n)), (2, 2 * c * c - a * a - b * b, (-2 * a, -2 * b, 4 * c)),
         (3, a * b * c, (b * c, a * c, a * b)), (3, a ** 3 - 3 * a * b * b, (3 * a * a - 3 * b * b, -6 * a * b, n)),
         (3, 2 * c ** 3 - 3 * c * (a * a + b * b), (-6 * a * c, -6 * b * c, 6 * c * c - 3 * (a * a + b * b)))]
    return [(l, f, np.stack(g, -1) - l * f[:, None] * y) for l, f, g in P]
HA = harmonics(XC[:, :3])

def index_form(E, m):  # c is totally geodesic, so Ric(nu,nu) = R/2 - K; K psi^4 = 1 - 2 Laplacian(log psi), integrated by parts
    g, _, s = E.G(XC)
    psi = 1 + m * g
    R4 = 6 + 8 * m * (s + 3 * g) / psi
    n = len(HA)
    Q, M = np.zeros((n, n)), np.zeros((n, n))
    for i, (li, fi, gi) in enumerate(HA):
        for j, (lj, fj, gj) in enumerate(HA):
            gg, ff = np.sum(gi * gj, -1), fi * fj
            lapff = 2 * gg - (li * (li + 1) + lj * (lj + 1)) * ff
            Q[i, j] = np.sum(WC * (gg - (R4 / 2 - 1) * ff - 2 * np.log(psi) * lapff))
            M[i, j] = np.sum(WC * ff)
    L = np.linalg.inv(np.linalg.cholesky(M))
    return np.linalg.eigvalsh(L @ Q @ L.T)

for m in MASSES:
    ev, pred = index_form(E, m), 12 * m * np.cos(E.th)
    check('m = %.0e: one negative eigenvalue' % m, ev[0] < -1.9 and np.all(ev[1:] > 0), 'eigenvalues %.4f, %.3e, %.3e, %.3e, %.3f' % tuple(ev[:5]))
    check('the three small ones are 12 m cos(theta)', np.max(abs(ev[1:4] / pred - 1)) < 1e-2, 'quotients %.5f, %.5f, %.5f' % tuple(ev[1:4] / pred))
check('control: with -m in place of m there are four negative eigenvalues', np.sum(index_form(E, -1e-7) < 0) == 4)

print('E. The surfaces that exclude other minimal surfaces (psi^2 H > 0)')
def H(x, nu, H0, m):
    phi, dphi, _ = E.psi(x, m, A)
    return H0 + 4 * np.sum(dphi * nu, -1) / (1 + phi)

n = 200000
for m in MASSES:
    t = np.exp(rng.uniform(np.log(1e-6), np.log(np.cos(E.th + E.eta)), n))
    v = np.concatenate([unit(rng.normal(size=(n, 3))), np.zeros((n, 1))], 1)
    e4, s = np.array([0, 0, 0, 1.0]), np.sqrt(1 - t ** 2)[:, None]
    lo = np.min(H(s * v + t[:, None] * e4, t[:, None] * v - s * e4, 2 * t / s[:, 0], m) / t)
    check('step 1, m = %.0e' % m, lo > 0, 'smallest H/t = %.4f' % lo)
    lo = 1e9
    for sg in np.linspace(0, 1, 41):
        z = np.array([np.sin(sg * E.th), 0, 0, np.cos(sg * E.th)])
        rad = (1 - sg) * E.th + E.eta
        x, nu = around(z, rad, 5000)
        lo = min(lo, np.min(H(x, nu, 2 / np.tan(rad), m)))
    check('step 2, m = %.0e' % m, lo > 0, 'smallest H = %.4f' % lo)
    r = np.exp(rng.uniform(np.log(2 * m), np.log(E.eta), n))
    x, nu = around(E.p, r, n)
    lo = np.min(H(x, nu, 2 / np.tan(r), m) * r)
    check('step 3, m = %.0e' % m, lo > 0, 'smallest r H = %.4f' % lo)
    s = rng.uniform(0.52, 2, n)
    x, nu = around(E.p, m * s, n)
    h = H(x, nu, 2 / np.tan(m * s), m) * m
    err = np.max(abs(h - 2 / s * (2 * s - 1) / (2 * s + 1)))
    check('step 4, m = %.0e' % m, np.min(h) > 0 and err < 1e-2, 'smallest m H = %.4f, distance from Schwarzschild %.1e' % (np.min(h), err))
    x, nu = around(E.p, 0.4 * m, 1000)
    check('control: inside the horizon the sign is reversed', np.max(H(x, nu, 2 / np.tan(0.4 * m), m)) < 0)
xx, nn = around(np.array([0, 0, 0, 1.0]), E.th + E.eta, 20000)
check('control: step 2 fails for m = 0.02', np.min(H(xx, nn, 2 / np.tan(E.th + E.eta), 0.02)) < 0)

print('F. Numbers in the proof of Lemma 3')
f = np.linspace(-3, 3, 600001)
check('N(f) <= 112 f^2 for |f| <= 3', np.all(N(f) <= 112 * f * f + 1e-9))
t = np.linspace(0, 2, 200001)
check('D stays positive near the hole for a = 252; on d >= m/4 every a > 10.875 is enough there', np.min(near_b(252, t)) > 241 and abs(near_b(10.875, 2)) < 1e-12)
check('control: 111 is not enough', np.any(N(f) > 111 * f * f + 1e-9))
x = np.exp(np.linspace(-5, 8, 400001))
check('x^2/4 + 2 - 3 log x > 0', np.min(x * x / 4 + 2 - 3 * np.log(x)) > 0.8)
d = np.linspace(1e-6, 0.5, 100001)
check('d cot d >= 3/4 for d <= 1/2', np.min(d / np.tan(d)) > 0.75)

print('RESULT ' + ('ALL CHECKS PASSED' if not bad else 'NOT ALL CHECKS PASSED: %d' % len(bad)))
raise SystemExit(1 if bad else 0)
