This directory contains the stand-alone SfM sources used by WishMVS for optional relighting.
They are a subset of [FlashSfM](https://github.com/harryzhangzhx/FlashSfM/tree/eefa597536ebf11c272cc613cd42bde6b11905ae)
at revision `eefa597536ebf11c272cc613cd42bde6b11905ae`. See LICENSE, NOTICE and CITATION.cff.
The external renderer, datasets, toolchains, and Gaussian training code are not included.

The local edit in `flashsfm/pipeline.py` adds an optional feature callback after voting so that failed cameras can be tried against 3D landmarks without running SIFT again.

WishMVS builds the native library under build/relight and loads it from there through an environment variable. This changes only the library path in flashsfm/lib.py.
