# Third-Party Notices

These notices identify upstream code and data incorporated into OneComp.
Separately installed dependencies are distributed under their own licenses.

| Upstream material | OneComp location | License or attribution |
| --- | --- | --- |
| [QuaRot Hadamard implementation](https://github.com/spcl/QuaRot/blob/main/quarot/functional/hadamard.py) | [`onecomp/pre_process/hadamard_utils.py`](onecomp/pre_process/hadamard_utils.py) | [Apache-2.0](LICENSES/Apache-2.0.txt) for QuaRot. Its Hadamard implementation also credits QuIP#. |
| [QuIP# Hadamard implementation](https://github.com/Cornell-RelaxML/quip-sharp/blob/main/lib/utils/matmul_had.py) | [`onecomp/pre_process/hadamard_utils.py`](onecomp/pre_process/hadamard_utils.py) | QuIP# publishes under [GPLv3](https://github.com/Cornell-RelaxML/quip-sharp/blob/main/LICENSE). The provenance and applicable terms of the parts incorporated into OneComp still need confirmation. |
| [N. J. A. Sloane's Library of Hadamard Matrices](https://neilsloane.com/hadamard/) | Precomputed matrices in [`onecomp/pre_process/hadamard_utils.py`](onecomp/pre_process/hadamard_utils.py) | The source file credits the library. Terms for the incorporated tables still need confirmation. |
| [Stiefel-manifold optimizer by Jun Li](https://github.com/JunLi-Galios/Optimization-on-Stiefel-Manifold-via-Cayley-Transform/blob/master/stiefel_optimizer.py) | [`onecomp/pre_process/optimizer.py`](onecomp/pre_process/optimizer.py) | MIT, copyright (c) 2020 Jun Li. The MIT notice is below. |
| [`ARC_compaction_CMU_PJ` reference implementation](onecomp/compaction/__init__.py) | [`onecomp/compaction/`](onecomp/compaction/) | [Apache-2.0](LICENSES/Apache-2.0.txt) as identified in the source headers. |
| QEP development implementation, related to [FujitsuResearch/qep](https://github.com/FujitsuResearch/qep) | [`onecomp/quantizer/gptq/_gptq.py`](onecomp/quantizer/gptq/_gptq.py), [`onecomp/quantizer/dbf/dbf_original.py`](onecomp/quantizer/dbf/dbf_original.py), and the [block-wise PTQ implementation](onecomp/post_process/_blockwise/) | The public [QEP project uses MIT](https://github.com/FujitsuResearch/qep/blob/main/LICENSE), copyright (c) 2025 Fujitsu Research. The original development revisions referenced in the source still need confirmation. |

## MIT notice for the upstream projects listed above

```text
Copyright (c) 2020 Jun Li
Copyright (c) 2025 Fujitsu Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
