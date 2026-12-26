# Licensed under the Apache License, Version 2.0.
"""Emit straight-line FP64 recurrences for the PVC mixed-range three-center build.

For exponents p on the bra product and b on the ket, write u=P-A, x=P-C,
d=B-A, lambda=b/(p+b). For target ket degree L, rescale the vertical integrals
H(i,0,k,m) by (2b)^(|k|-L) lambda^m. The bra recurrence is then independent
of b and can follow the ket contraction. The contracted seeds are

    Q(0,m,h) = sum_b (2b)^(h-L) lambda^m F_m(b)
    Q(k+e,m,h) = 2p x_e Q(k,m+1,h)
                 + k_e (Q(k-e,m,h+1) - 2p Q(k-e,m+1,h)).

Here F includes both range terms and the Gaussian prefactor. For
Z(0,k,m) = Q(k,m,0) the scaled bra recurrence is

    Z(i+e,k,m) = u_e Z(i,k,m) - x_e Z(i,k,m+1)
                 + i_e/(2p) (Z(i-e,k,m) - Z(i-e,k,m+1))
                 + k_e Z(i,k-e,m+1).

The rescaling is unity at |k|=L and m=0. The horizontal translation and
spherical transformation act on the bra only. Emit each common expression
once. The C++ compiler can keep the small angular recurrences in registers.
"""
from collections import defaultdict
from itertools import product
from math import factorial, prod
from pathlib import Path
import sys

# Sparse columns of cart2sph(l, normalized='sp'), in libcint order. Keep
# the generator independent of NumPy and PySCF at CMake build time.
SPHERICAL = (
    (((0, 1.),),),
    (((0, 1.),), ((1, 1.),), ((2, 1.),)),
    (((1, 1.0925484305920792),),
     ((4, 1.0925484305920792),),
     ((0, -.31539156525252), (3, -.31539156525252), (5, .63078313050504)),
     ((2, 1.0925484305920792),),
     ((0, .5462742152960396), (3, -.5462742152960396))),
    (((1, 1.7701307697799304), (6, -.5900435899266435)),
     ((4, 2.8906114426405543),),
     ((1, -.4570457994644657), (6, -.4570457994644657), (8, 1.8281831978578629)),
     ((2, -1.1195289977703462), (7, -1.1195289977703462), (9, .7463526651802308)),
     ((0, -.4570457994644657), (3, -.4570457994644657), (5, 1.8281831978578629)),
     ((2, 1.4453057213202771), (7, -1.4453057213202771)),
     ((0, .5900435899266435), (3, -1.7701307697799304))),
)

ZERO = (0, 0, 0)


def cartesian(l):
    return [(i, j, l-i-j) for i in range(l, -1, -1) for j in range(l-i, -1, -1)]


def axis(powers):
    return next(i for i, t in enumerate(powers) if t)


def shift(powers, d, amount=-1):
    return tuple(t + (amount if i == d else 0) for i, t in enumerate(powers))


class Expansion:
    def __init__(self, li, lj, lk):
        self.li, self.lj, self.lk = li, lj, lk
        self.lines = []
        self.names = {}
        self.expressions = {}

    def store(self, key, expr):
        if expr not in self.expressions:
            name = 'g' + str(len(self.expressions))
            self.lines.append(f'    const double {name}={expr};')
            self.expressions[expr] = name
        self.names[key] = self.expressions[expr]
        return self.names[key]

    def ket(self, k, m, h=0):
        key = ('Q', k, m, h)
        if key in self.names:
            return self.names[key]
        if h > self.lk//2 or m > self.li+self.lj+self.lk:
            raise ValueError('Invalid contracted seed index')
        if k == ZERO:
            return f'f[{h}][{m}]'
        d = axis(k)
        p = shift(k, d)
        expr = f'v{d}*{self.ket(p, m+1, h)}'
        if p[d]:
            q = shift(p, d)
            a = self.ket(q, m, h+1)
            b = self.ket(q, m+1, h)
            expr += f'+{p[d]}*({a}-twice*{b})'
        return self.store(key, expr)

    def moment(self, i, j, k, m=0):
        key = (i, j, k, m)
        if key in self.names:
            return self.names[key]
        if j != ZERO:
            d = axis(j)
            y = shift(j, d)
            expr = f'{self.moment(shift(i,d,1),y,k,m)}-d{d}*{self.moment(i,y,k,m)}'
            return self.store(key, expr)
        if i == ZERO:
            return self.ket(k, m)
        d = axis(i)
        p = shift(i, d)
        expr = f'u{d}*{self.moment(p,j,k,m)}-x{d}*{self.moment(p,j,k,m+1)}'
        if p[d]:
            q = shift(p, d)
            expr += f'+{p[d]}*half*({self.moment(q,j,k,m)}-{self.moment(q,j,k,m+1)})'
        if k[d]:
            expr += f'+{k[d]}*{self.moment(p,j,shift(k,d),m+1)}'
        return self.store(key, expr)

    def emit(self):
        ni = 2*self.li+1
        bra_i, bra_j = cartesian(self.li), cartesian(self.lj)
        for c, k in enumerate(cartesian(self.lk)):
            for t, col_j in enumerate(SPHERICAL[self.lj]):
                for s, col_i in enumerate(SPHERICAL[self.li]):
                    terms = []
                    for iy, aj in col_j:
                        for ix, ai in col_i:
                            v = self.moment(bra_i[ix], bra_j[iy], k)
                            w = aj*ai
                            terms.append(v if w == 1 else f'{w:.17g}*{v}')
                    expr = '+'.join(terms).replace('+-', '-')
                    self.lines.append(f'    put({t*ni+s},{c},{expr});')
        key = 100*self.li + 10*self.lj + self.lk
        order = self.li + self.lj + self.lk
        if order > 9:
            raise ValueError('Boys order exceeds the reference table')
        return f"""template<> struct Expansion<{key}> {{
    template<class T> static inline __attribute__((always_inline))
    void eval(const double f[][{order+1}], T put, double d0, double d1, double d2,
              double u0, double u1, double u2, double x0, double x1, double x2,
              double twice, double half) {{
    const double v0=twice*x0,v1=twice*x1,v2=twice*x2;
""" + '\n'.join(self.lines) + '\n    }\n};\n'


def generate():
    # f,f with a g ket needs order ten. Leave that bra to the general path.
    return ''.join(Expansion(i, j, k).emit() for i in range(4)
                   for j in range(min(i+1, 3)) for k in range(5))


# Classes are chosen by angular momentum only. A complete contracted
# Boys expansion gives both first derivatives from one shared raised
# moment. Shell classes outside these sets stay on the Rys schedule.
_DIRECT = (1, 2, 3, 4, 100, 101, 102, 103, 104, 110, 111, 112, 200, 201, 202, 210, 211, 220, 300, 301, 310)
_STREAM = (113, 114, 203, 204, 212, 213, 221, 222, 302, 303, 311, 312, 320)
_PERMUTE = (214, 223, 304, 313, 321, 322, 331)
_GENERAL = (224, 314, 323, 332)


class Derivative(Expansion):
    def __init__(self, i, j, k):
        super().__init__(i+1, j, k)

    def contraction(self, column=None):
        """Contract D before extracting the two first derivatives.

        The two raised integrals obey H(i,j+e) = H(i+e,j) - d_e H(i,j).
        Lowering either exponent leaves the corresponding other index
        unchanged. Derivatives on the auxiliary center follow by translation.
        """
        ii, jj = cartesian(self.li-1), cartesian(self.lj)
        self.lines.append('    double e=0.,p0=0.,p1=0.,p2=0.,a0=0.,a1=0.,a2=0.,'
                          'b0=0.,b1=0.,b2=0.;')
        for col, z in enumerate(cartesian(self.lk)):
            if column is not None and col != column:
                continue
            for b, y in enumerate(jj):
                for a, x in enumerate(ii):
                    pos = (col*len(jj)+b)*len(ii)+a
                    w = f't{pos}'
                    self.lines.append(f'    const double {w}=dm({pos});')
                    self.lines.append(f'    e=fma({w},{self.moment(x,y,z)},e);')
                    for d in range(3):
                        raised = self.moment(shift(x,d,1), y, z)
                        self.lines.append(f'    p{d}=fma({w},{raised},p{d});')
                        if x[d]:
                            lower = self.moment(shift(x,d), y, z)
                            self.lines.append(f'    a{d}=fma({x[d]}*{w},{lower},a{d});')
                        if y[d]:
                            lower = self.moment(x, shift(y,d), z)
                            self.lines.append(f'    b{d}=fma({y[d]}*{w},{lower},b{d});')
        for d in range(3):
            self.lines.append(f'    out.a[{d}]+=fma(ai2,p{d},-a{d});')
            self.lines.append(f'    out.b[{d}]+=fma(aj2,fma(-d{d},e,p{d}),-b{d});')
        return '\n'.join(self.lines)

    def cost(self):
        # Prefer a representative with a smaller peak number of live
        # moments. Ties are resolved by the total number of expressions.
        import re
        start, end = {}, {}
        for i, line in enumerate(self.lines):
            for name in re.findall(r'g[0-9]+', line):
                start.setdefault(name, i)
                end[name] = i
        delta = [0]*(len(self.lines)+1)
        for name, first in start.items():
            delta[first] += 1
            delta[end[name]+1] -= 1
        high = count = 0
        for change in delta:
            count += change
            high = max(high, count)
        return high, len(start)


def permute(t, p):
    out = [0]*3
    for i, target in enumerate(p):
        out[target] = t[i]
    return tuple(out)


def packed_indices(shell, p):
    # The Cartesian d and f shells have six and ten components. Store
    # one 4-bit index per component in a 64-bit immediate.
    cols = cartesian(shell)
    if len(cols) > 16:
        raise ValueError('Too many Cartesian components')
    return sum(cols.index(permute(t, p)) << (4*i) for i, t in enumerate(cols))


def derivative_orbit(i, j, k, group):
    from itertools import permutations

    def candidate(index):
        d = Derivative(i, j, k)
        body = d.contraction(index)
        return d.cost(), index, body

    # All columns in an orbit use the same recurrence after permuting
    # the three coordinates. Remap the two bra indices and the ket
    # component, then undo the permutation on both force vectors.
    _, rep, body = min(candidate(index) for index in group)
    cols = cartesian(k)
    ni, nj = len(cartesian(i)), len(cartesian(j))
    before, after = [], []
    for part, index in enumerate(group):
        p = next(q for q in permutations(range(3)) if permute(cols[rep], q) == cols[index])
        im, jm = packed_indices(i, p), packed_indices(j, p)
        init = ''.join(f'{a}{h}={a.upper()}{p[h]};' for a in 'dux' for h in range(3))
        before.append(f'case {part}: {init} im={im}ull; jm={jm}ull; zz={index}; break;')
        save = ''.join(f'out.{a}[{p[h]}]+=sub.{a}[{h}];' for a in 'ab' for h in range(3))
        after.append(f'case {part}: {save} break;')
    init, save = '\n'.join(before), '\n'.join(after)
    body = body.replace('out.', 'sub.').replace('=dm(', '=rd(')
    return f"""#pragma unroll 1
        for(int part=0;part<{len(group)};++part){{
            double d0=0.,d1=0.,d2=0.,u0=0.,u1=0.,u2=0.,x0=0.,x1=0.,x2=0.;
            uint64_t im=0,jm=0;
            int zz=0;
            switch(part){{
{init}
            }}
            auto rd=[=](int t){{
                int a=int((im>>(4*(t%{ni})))&15u);
                int b=int((jm>>(4*(t/{ni}%{nj})))&15u);
                return dm((zz*{nj}+b)*{ni}+a);
            }};
            const double v0=twice*x0,v1=twice*x1,v2=twice*x2;
            Force sub={{}};
{body}
            switch(part){{
{save}
            }}
        }}"""


def derivative_class(key):
    i, j, k = key//100, key//10 % 10, key % 10
    if not (0 <= j <= i <= 3 and k <= 4 and i+j+k+1 <= 9):
        raise ValueError('Invalid derivative class')
    if key in _PERMUTE + _GENERAL:
        axes = 'DUX'
        groups = {}
        for index, ket in enumerate(cartesian(k)):
            groups.setdefault(tuple(sorted(ket)), []).append(index)
        body = '\n'.join(derivative_orbit(i, j, k, g) for g in groups.values())
    else:
        axes = 'dux'
        body = ('    const double v0=twice*x0,v1=twice*x1,v2=twice*x2;\n'
                + Derivative(i, j, k).contraction())
    names = ','.join(f'double {a}{d}' for a in axes for d in range(3))
    return f"""template<> struct Primitive<{key}> {{
    static constexpr bool streamed = {'false' if key in _DIRECT else 'true'};
    static constexpr bool general = {'true' if key in _GENERAL else 'false'};
    template<class Read> static inline __attribute__((always_inline))
    void eval(const double f[][{i+j+k+2}],Read dm,{names},
              double twice,double half,double ai2,double aj2,Force& out) {{
{body}
    }}
}};
"""


def generate_derivatives():
    keys = sorted(_DIRECT + _STREAM + _PERMUTE + _GENERAL)
    if len(set(keys)) != len(keys):
        raise ValueError('Overlapping derivative classes')
    text = ''.join(derivative_class(key) for key in keys)
    return text + 'using Schedule = Dispatch<' + ', '.join(map(str, keys)) + '>;\n'


def _hermite_terms(powers):
    """Hermite expansion of one Cartesian primitive about its own center.

    In one dimension x**l times a Gaussian of exponent a contributes the
    (l-2h)-th center derivative with coefficient
    l! / (2**h h! (l-2h)!) times (1/(2a))**(l-h).
    """
    def factor(l, h):
        return factorial(l) // (2**h * factorial(h) * factorial(l-2*h))

    for h in product(*(range(t//2+1) for t in powers)):
        index = tuple(t-2*k for t, k in zip(powers, h))
        yield index, sum(powers)-sum(h), prod(factor(t, k) for t, k in zip(powers, h))


def _auxiliary_pair(a, b):
    # R=A-B. The (-1)**b from all ket derivatives is in the primitive
    # prefactor. Collect equal total orders before differentiating in R.
    terms = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for i, left in enumerate(cartesian(a)):
        for j, right in enumerate(cartesian(b)):
            for ix, p, fi in _hermite_terms(left):
                for jx, q, fj in _hermite_terms(right):
                    index = tuple(x+y for x, y in zip(ix, jx))
                    terms[index][p, q][i, j] += fi*fj

    out = [f'template<> struct Pair<{a},{b}> {{',
           '    template<class Read> static inline __attribute__((always_inline))',
           '    void eval(double x,double y,double z,double u,double v,const double *F,Read read,double *sum) {']

    def emit(s):
        out.append('        ' + s)

    def power(s, k):
        return '1.' if k == 0 else s if k == 1 else s+str(k)

    for s, n in [('u', a), ('v', b)]:
        for k in range(2, n+1):
            emit(f'double {s}{k}={power(s,k-1)}*{s};')

    seen = set()

    def derivative(t, k=0):
        if not sum(t):
            return f'F[{k}]'
        name = 'r' + ''.join(map(str, t)) + '_' + str(k)
        if name in seen:
            return name
        # A unit power needs no second branch in the recurrence.
        d = next((i for i in range(3) if t[i] == 1), axis(t))
        first = derivative(shift(t, d), k+1)
        x = 'xyz'[d]
        if t[d] == 1:
            expr = f'{x}*{first}'
        else:
            second = derivative(shift(t, d, -2), k+1)
            expr = f'fma({x},{first},{t[d]-1}.*{second})'
        emit(f'double {name}={expr};')
        seen.add(name)
        return name

    for n, t in enumerate(sorted(terms, key=lambda t: (sum(t), t), reverse=True)):
        factors = []
        for (p, q), weights in sorted(terms[t].items()):
            acc = []
            for (i, j), w in weights.items():
                term = f'read({i},{j})'
                acc.append(term if w == 1 else f'{w}.*{term}')
            factors.append('('+power('u', p)+'*'+power('v', q)+')*('+'+'.join(acc)+')')
        force = [derivative(shift(t, d, 1)) for d in range(3)]
        emit(f'double d{n}=' + '+\n            '.join(factors) + ';')
        for d, val in enumerate(force):
            emit(f'sum[{d}]=fma(d{n},{val},sum[{d}]);')
    out += ['    }', '};']
    return '\n'.join(out)


def generate_auxiliary():
    return '\n'.join(_auxiliary_pair(a, b) for a in range(5) for b in range(a+1)) + '\n'


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(generate(), encoding='ascii')
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(generate_derivatives(), encoding='ascii')
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(generate_auxiliary(), encoding='ascii')
