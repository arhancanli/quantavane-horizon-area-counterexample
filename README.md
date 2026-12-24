# The area inequality for two horizons with a positive cosmological constant fails also without further minimal surfaces

**Arhan Canli** (Quantavane). Preprint, version 1.1, 26 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
For the Schwarzschild-de Sitter solution the areas of the black hole horizon and of the cosmological horizon satisfy

A_b + A_c + √(A_b A_c) = 12π/Λ.

With matter one would expect at most 12π/Λ. For time symmetric initial data this inequality is known to fail in general. In the known examples there are further minimal surfaces between the two horizons, or the region has another topology. R. A. Mittermeier asked on 8 December 2026 ([Zenodo 24971805](https://doi.org/10.5281/zenodo.24971805), Question 9.1) whether the inequality holds for a shell S² × [0,1] with scalar curvature R ≥ 2Λ, bounded by a strictly stable and an unstable minimal sphere, if there is no further closed minimal surface.

## The answer
No. **Theorem 1.** For every number C between 0 and 1 there are smooth metrics g_m on S² × [0,1], for all small m > 0, with R > 2Λ everywhere and
- (i) both boundary spheres are minimal; the first (b) is strictly stable; the second (c) is totally geodesic, has Morse index one and no Jacobi field;
- (ii) there is no closed minimal surface in the interior, embedded or immersed;
- (iii) A_b + A_c + √(A_b A_c) = (12π/Λ)(1 + 2(1 − C)m + o(m)), which is larger than 12π/Λ. Here Λ = 3, and m is the mass of the black hole.

## Why
In empty de Sitter space the slice is a round hemisphere. A mass at the angle θ from the centre lowers the area of the cosmological horizon in proportion to cos θ, the redshift factor. The term √(A_b A_c) does not depend on the place of the black hole. So a small black hole far from the centre gives too large a sum. It needs a counterweight on the other side of the centre. For initial data ordinary matter there is allowed. In the examples the hole and the counterweight both lie at the angle θ, and the loss is smaller than √(A_b A_c) if θ is larger than 60°. With the counterweight at another angle θ′ the hole can be at every angle θ between 0 and 90°: θ′ > 90° − θ/2 is enough (R. A. Mittermeier, [version 2 of his note](https://doi.org/10.5281/zenodo.25608167), Section 9.2; an explicit potential for this case is in Section 5(d) of the paper). The metrics are ψ⁴ times the round metric, with an explicit ψ. Other minimal surfaces are excluded by the maximum principle with round spheres.

## What it does not say
- It is a statement about initial data. It says nothing about static or stationary states. For static regions S² × [0,1] with the dominant energy condition the inequality is proved in [another paper](https://github.com/arhancanli/quantavane-horizon-area-law-matter), and for stationary regions, also rotating ones, under further hypotheses in [a second one](https://github.com/arhancanli/quantavane-horizon-area-law-dynamical) (Corollary 2). Under weaker conditions on the matter it is open, as far as we know, and A_b + A_c < 12π/Λ is derived under the assumptions of [a third paper](https://github.com/arhancanli/quantavane-horizon-area-bound) (version 3.0, Theorem A).
- In the examples A_b + A_c < 12π/Λ. This does not hold for all such data: R. A. Mittermeier constructed data with c of index one and A_b + A_c > 12π/Λ (Theorem 9.4(b) of [version 2 of his note](https://doi.org/10.5281/zenodo.25608167)). By Theorem 9.4(a) there, the inequality A_b + A_c + √(A_b A_c) ≤ 12π/Λ fails in every C¹ neighbourhood of every Schwarzschild-de Sitter solution with two horizons.
- It says nothing about event horizons, and it does not contradict the theorem of Maeda, Koike, Narita and Ishibashi.
- That the inequality can fail for time symmetric data was known before. What we add is property (ii), together with (i): Mittermeier's Proposition 8.2(d) has (i), but not (ii). We have not found an earlier answer to the question. The search and its gaps are described in Section 6 of the paper.

## Credits
- The question: R. A. Mittermeier, Question 9.1 of the paper above. Proposition 8.2 and Remark 8.3 there contain data that violate the inequality, with further minimal surfaces or another topology. Theorem 1.1 there is the inequality in spherical symmetry, under the dominant energy condition, if all spheres strictly between the two horizons are untrapped.
- G. W. Gibbons ([arXiv:hep-th/9809167](https://arxiv.org/abs/hep-th/9809167), (41) to (44)): the inequality for time symmetric slices, if an inverse mean curvature flow runs from one horizon to the other, and the bound 12π/Λ for a surface of index one.
- C. T. Cruz, L. L. de Lima, J. F. Montenegro ([arXiv:1411.1600](https://arxiv.org/abs/1411.1600)): deformations between the horizons of Schwarzschild-de Sitter data; they concluded that the Penrose inequality has no analogue for Λ > 0.
- P. Sweeney Jr. ([arXiv:2308.03184](https://arxiv.org/abs/2308.03184)) and S. Brendle, F. C. Marques, A. Neves ([arXiv:1004.3088](https://arxiv.org/abs/1004.3088)): the constructions behind other examples.
- V. Agostiniani, S. Borghini, L. Mazzieri ([arXiv:2603.01543](https://arxiv.org/abs/2603.01543)): an inequality of Penrose type under the same hypotheses, with another mass.
- Bounds for single horizons: T. Shiromizu, K. Nakao, H. Kodama, K. Maeda (1993); S. A. Hayward, T. Shiromizu, K. Nakao ([arXiv:gr-qc/9309004](https://arxiv.org/abs/gr-qc/9309004)); F. C. Marques, A. Neves ([arXiv:1105.4632](https://arxiv.org/abs/1105.4632)).

## Program
`programs/verify.py` (Python 3.9 or newer with numpy, less than a minute) tests the formulas and inequalities of the proof at one example with θ = 75° and four masses from m = 5·10⁻⁷ down to 10⁻⁹: the potential G, the condition R > 2Λ in each region of the proof with the place of the smallest margin, the areas of b and c, the second variation of c, and the mean curvature of the surfaces that exclude other minimal surfaces. It has controls that must fail. For a black hole at 50° the inequality holds. It uses floating-point numbers at sample points. The proof does not depend on it.

    cd programs && ./run_and_check.sh python3 verify.py

The paper compiles with any LaTeX: `pdflatex main.tex` twice.

## Status
Not peer reviewed. [Version 2 of R. A. Mittermeier's note](https://doi.org/10.5281/zenodo.25608167) states the theorem (Theorem 9.3); according to the note, its program tests the formulas behind it. The proof has not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proof, the program, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Changes since version 1.0
Version 1.1 (26 December 2026): Theorem 1, its proof and the program are unchanged. New: results of R. A. Mittermeier's note, version 2, one of which answers a question that version 1.0 left open; a remark on the place of the hole with an explicit potential, which the program does not test; what is known in equilibrium; credit to G. W. Gibbons, overlooked before.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
