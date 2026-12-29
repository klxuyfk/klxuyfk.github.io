---
date: 2026-12-29
slug: how-many-46s-d7
description: >-
  Integer-only approximation formulas for 1/π built at the CM point D = −7 can carry at most two
  printed constants equal to ±46, and two is attained. Proofs, examples and what was checked.
categories:
  - Mathematics
  - cm-ramanujan-pi
translation: /ja/blog/how-many-46s-d7/
about_software:
  - name: cm-ramanujan-pi
    repo: https://github.com/klxuyfk/cm-ramanujan-pi
    programmingLanguage: Python
---

# How many constants equal to 46 can a D = −7 approximation of 1/π carry?

Approximation formulas for $1/\pi$ in the style of Ramanujan's series can be written with nothing
but integers, fractions, a recurrence and a summation sign. That invites a playful question: if we
only care about the *value* of the printed integers, how many of them can be exactly $\pm 46$ at
the same time? For the family below the answer is **two**. The upper bound is arithmetic and its
algebraic part has been checked in Lean; the bound is reached by explicit formulas.

<!-- more -->

## The family

Take the Gauss hypergeometric function $F = {}_2F_1(a,b;1;z)$ with $(a,b)\in(0,1)^2$ and put $z$
at the singular value of the modular $\lambda$-function for discriminant $D=-7$:

$$
16\lambda^2-\lambda+1=0,\qquad \lambda=\frac{1+i\sqrt{63}}{32},\qquad |\lambda|=\frac14 .
$$

The number $\mu = 16\lambda$ is an algebraic integer, so the traces
$T_n=\mu^n+\bar\mu^{\,n}$ are integers with

$$
T_n=T_{n-1}-16\,T_{n-2},\qquad T_0=2,\quad T_1=1,\qquad \frac{T_n}{16^n}=\lambda^n+\bar\lambda^{\,n}.
$$

Replacing $\lambda^n$ by $T_n/16^n$ gives formulas of the shape

$$
\begin{gathered}
\frac1\pi\;\approx\;\frac{p}{q}\sum_{n\ge 0}(An+B)\,c_n\,\frac{T_n}{16^{\,n}},\\
c_n=\frac{(a)_n\,(b)_n}{(n!)^2}.
\end{gathered}\tag{1}
$$

**These are approximations, not identities.** Because $T_n$ is real, the sum $\Sigma$ is real
for *any* integers $A,B$, and the error is set by how well $p/q$ approximates $1/(\pi\Sigma)$.
For rational $a,b$ that number is never rational, so no formula of type (1) is exact. This
follows from a transcendence theorem for periods (Huber and Wüstholz, *Transcendence and Linear
Relations of 1-Periods*, 2022, Theorem 16.2); the argument is not formalised. With the
canonical construction below, the residual is typically between about $10^{-10}$ and $10^{-7}$;
the tuned examples further down reach about $10^{-16}$.

### What is counted

The printed integers split into two groups.

- **Free slots:** $A$, $B$, $p$, $q$. They move with $(a,b)$.
- **Structural slots:** the base $16$, the recurrence coefficients $1,-16$ and the initial values
  $2,1$. For another discriminant they come from the quadratic factor
  $\alpha x^2+\beta x+\gamma$ that carries $\lambda$: base $\alpha$, recurrence
  $(-\beta,-\alpha\gamma)$, initial values $(2,-\beta)$.

The parameters $a,b$ are search handles and are not counted. A constant counts when its value is
$\pm46$; digits do not matter.

A normal form is needed, otherwise the count is meaningless: $(-n+1)$ can be written as
$(-46n+46)$ with the prefactor divided by 46, adding two "46s" without changing anything.
So (1) is always written with $\gcd(A,B)=1$, $B>0$, $\gcd(p,q)=1$, $q>0$.

The *canonical construction* used for the searches takes $r=-\operatorname{Im}F/\operatorname{Im}T$
with $T=\lambda F'(\lambda)$, picks $A/B$ as the closest fraction to $r$ among candidates with
denominator at most $10^4$, and sets $p/q = K/2$ with $K$ the best rational approximation of
$2/(\pi\Sigma)$ with denominator at most $10^6$.

## The upper bound: two

**Lemma B (coprimality).** In normal form, at most one of $A,B$ and at most one of $p,q$ can be
$\pm46$, because two of them would share the factor 46. So the free slots hold at most two.

**Lemma A (the structural slots never equal ±46).** The singular value satisfies
$j\,\lambda^2(1-\lambda)^2 = 256\,(1-\lambda+\lambda^2)^3$, so $\lambda$ is a root of

$$
\begin{aligned}
P_j(x)={}&256x^6-768x^5+(1536-j)x^4\\
&+(2j-1792)x^3+(1536-j)x^2\\
&-768x+256 .
\end{aligned}
$$

A representation of type (1) needs $\lambda$ to be a non-real quadratic number. Then $j$, a
rational function of $\lambda$, lies in the imaginary quadratic field $\mathbb{Q}(\lambda)$, so the
class number is at most 2. For class number 1 or 2 every such $j$ is real, and a real element of
$\mathbb{Q}(\lambda)$ is rational. So $j$ is rational and the class number is one; since $j$ is also
an algebraic integer, $P_j$ has integer coefficients. Its leading and constant coefficients are $256=2^8$. By Gauss's lemma,
the leading coefficient $\alpha$ and constant term $\gamma$ of any primitive integer factor
$\alpha x^2+\beta x+\gamma$ divide 256, so they are powers of two, and so is $\alpha\gamma$; none
of them can be 46. If $|\beta|=46$, then $\beta$ is even, so primitivity forces $\alpha=1$ or
$\gamma=1$ and hence $\alpha\gamma\le 256$. A non-real root needs $4\alpha\gamma>\beta^2=2116$,
that is $\alpha\gamma>529$, which is impossible. The initial value 2 is not 46 either.

**Theorem (at most two).** For every CM discriminant that admits a formula of type (1), any
$(a,b)\in(0,1)^2$ and any normal-form choice of $A,B,p,q$, at most two printed constants equal
$\pm46$.

The bound needs neither the canonical construction nor any numerics. Among the class-number-one
orders, $D=-7$ is the only one whose $\lambda$ has a complex quadratic factor with $|\lambda|<1$
(the factor $16x^2-x+1$), so in practice the family lives at $D=-7$.

The same argument works for other targets $v$: whenever $v$ is even, $|v|$ is not a power of
two and $|v|\ge 34$, no structural slot can equal $v$, so again at most two constants can equal $v$.

## The case a + b = 1: only one

Earlier searches used $b=1-a$. There the canonical output never has $|A|$ or $|B|$ equal to 46,
so at most one constant (the prefactor numerator $p$) can be 46.

**Theorem 1 (scope: $0\le a\le 1$).** With $u=a(1-a)\in[0,\tfrac14]$ the coefficients $c_n$
depend only on $u$, and $r$ becomes an analytic function $g(u)$. Interval arithmetic over the
whole interval (3000 sub-intervals, 150 terms and a rigorous tail bound) gives

$$
g(u)\in[-1.01390,\,-1.01054].
$$

No reduced fraction with numerator or denominator $\pm46$ lies in this interval; the nearest ones
are at distance $\ge 7.8\times10^{-3}$, while the chosen approximation of $r$ is within
$2\times10^{-4}$. So $|A|,|B|\ne 46$. The smallest values observed are $|A|=74$, $|B|=73$.

The restriction to $0\le a\le 1$ matters. Outside it $u<0$ and the enclosure no longer applies:
for $a=733/281$, $b=-452/281$ the construction returns $A=-47$, $B=46$.

**Theorem 2.** Still with $a+b=1$ and $0<a<1$: since $|\Sigma|\ge 0.425\,|B|$ and
the enclosure of Theorem 1 forces $|B|\ge 71$, the denominator satisfies
$q\ge(1-10^{-6})\,\pi|\Sigma|$, so $q\ge 95$. Only $p$ can be 46.

## The case a + b ≠ 1: two is reached

Off the line $a+b=1$ the ratio spreads over roughly $[-1.0665,\,-0.9983]$ (a $400\times400$
grid over $(0,1)^2$; a numerical fact, not a proof). That range contains exactly three reduced
fractions with numerator or denominator $\pm46$: $-46/45$, $-47/46$ and $-49/46$. Following one
of these curves and asking for $p=46$ gives formulas with two 46s, for example

$$
\frac1\pi\approx\frac{46}{13195}\sum_{n\ge 0}(-46n+45)\,
\frac{\left(\tfrac{2043699}{2340307}\right)_n\left(\tfrac{2438337}{6130301}\right)_n}{(n!)^2}\,
\frac{T_n}{16^{\,n}},
$$

with $A=-46$ and $p=46$, residual $2.3\times10^{-16}$. On the curve $-47/46$ the same search gives
$\frac{46}{13483}\sum(-47n+46)\cdots$ with $a=2335247/2705604$, $b=2991622/7579545$ and residual
$8.5\times10^{-17}$, where $B=46$ and $p=46$.

**Classification.** Assuming the numerical range above, a canonical output with two 46s has
$(A,B)\in\{(-46,45),(-47,46),(-49,46)\}$ and $p=46$; the denominator is always at least 56, so
$q$ never contributes. Finding all of them reduces to one-dimensional root finding: $p=46$
occurs right next to the points of a curve where $46\pi\Sigma$ equals an integer $N$ coprime to 46
(at rational $(a,b)$ it is only extremely close to $N$). Counting one formula for each $(A,B,N)$,
the window $0.40\le a\le 0.992$ contains exactly **47**: every odd $N$ not divisible by 23 in $[13171,13217]$ on the
$-46/45$ curve (23 formulas) and in $[13457,13505]$ on the $-47/46$ curve (24 formulas). The
$-49/46$ curve gives none in the window.

## Appendix: the density of the digit string "46"

A different question counts the *digits*: what share of the printed digits can be covered by
the string "46"? Count each distinct printed integer once, and let a "46" contribute two digits.

- **For the series** $\frac{\sqrt2}{4}\sum(6n+1)\binom{2n}{n}^3(-512)^{-n}=\frac1\pi$, scaled by an
  integer $t$ and with the prefactor rationalised so that its denominator is $Mt$ (call $M$ the
  multiplier), the density for any fixed $M$ is at most $2/3$ plus a term that vanishes as $t$
  grows, and $2/3$ is reached in the limit. This bound belongs to that series only.
- **For** $\frac{2\sqrt2}{9}\sum(10n+1)\frac{(4n)!}{(n!)^4\,12^{4n}}=\frac1\pi$ with multiplier $M=1269$
  (prefactor $2\sqrt{39762}/(1269t)$), the asymptotic bound is $4/5$, and a 154-digit $t$ reaches $364/475\approx76.6\%$.
- **If the multiplier is not fixed**, the density of the same $(10n+1)$ series has no ceiling
  below 1. Choosing the multiplier with the Chinese remainder theorem gives 88.8 % with 20-digit
  blocks and 93.7 % with 40-digit blocks (numerically checked identities). So the asymptotic
  density is not an interesting target.
- **With every constant limited to 10 digits** the best found is
  $16/30\approx53.3\%$:

$$
\frac1\pi=\frac{\sqrt8}{9t}\sum_{n\ge0}(10t\,n+t)\,\frac{(4n)!}{(n!)^4\,12^{4n}},\qquad t=46464646,
$$

  with printed integers $8$, $9t=418181814$, $10t=464646460$, $t$, $12$ and $4$.

## What was checked, and how

| Statement | Status |
|---|---|
| Lemma A, Lemma B, the bound of two | proved; the algebra (for every integer $j$) is checked in Lean 4 with Mathlib |
| No formula of type (1) is an identity | proved from the transcendence of periods; not formalised |
| Only $D=-7$ among class-number-one orders | factorisation of $P_j$ for all 13 orders |
| Theorem 1, Theorem 2 | interval arithmetic and an analytic bound, for $0\le a\le1$ |
| Range of $r$ off $a+b=1$, the classification | numerical (grid); a two-variable enclosure would make it rigorous |
| The two-46 examples, the 47-formula family | each recomputed with the canonical construction and summed directly |
| Density bounds 2/3 and 4/5 (asymptotic), the 53.3 % formula | checked in Lean 4 (digit counting by certificates) |
| Density close to 1 | numerical construction |

The Lean proofs use only the standard axioms and contain no `sorry`. They cannot reach the
analytic side: whether a given series is an identity is outside today's Mathlib.

## Reproduce

[cm-ramanujan-pi](https://github.com/klxuyfk/cm-ramanujan-pi) (Python, mpmath) contains the
construction and a script that reproduces Theorems 1 and 2 and the first example. The Lean files
are in the [lean folder](https://github.com/klxuyfk/cm-ramanujan-pi/tree/main/lean) of the same
repository. The search for the 47-formula family and the density computations are not public
yet.
