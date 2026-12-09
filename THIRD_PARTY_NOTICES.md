# Third party code

## TreeScan

`third-party/TreeScan/` contains the CUDA TreeScan extension source from the
MambaTree repository's `GrootV/third-party/TreeScan` directory. The source is
retained under the MIT license declared by the upstream MambaTree project.

- Upstream: <https://github.com/EasonXiao-888/MambaTree>
- Source revision: `0857f0a12f6e46873d05e4b9a73d987e97b149c3`
- Upstream authors named in `setup.py`: Lin Song and Yicheng Xiao
- License: [`third-party/TreeScan/LICENSE`](third-party/TreeScan/LICENSE)
- Local changes: corrected the tree edge-weight gradient kernel and removed in-place root weight writes.

Other code in this repository also derives from MMDetection, WaterMask, and
GrootV. Refer to their source files and upstream license terms for those
components. The UIIS dataset is distributed separately by its original
authors; see the dataset links and citation in [`README.md`](README.md).
