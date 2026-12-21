# Model Converter — Release Notes

---

## Unreleased

### Converter & Toolchain

- Added VGF alias groups for compatible views of one scaled tensor, with
  matching value format, scale format, and block shape. Incompatible views are
  rejected before VGF serialization.

### Bug Fixes

- Fixed conflicting VGF binding IDs when a model returns an input unchanged.

### Build, Packaging & Dependencies

- Reduced Linux Release install, archive and wheel sizes by stripping the installed
  converter. The build directory retains the executable with symbols.
- Enabled link-time optimization by default for Release builds on supported
  toolchains except MSVC.

## Version 0.12.0 – *Experimental Block-Scaled Tensor Conversion*

### Converter & Toolchain

- Added experimental block-scaled tensor conversion and VGF serialization,
  including MXFP4, MXFP6 and MXINT8 formats, TOSA-packed constant values,
  E8M0 scales, and logical and block shapes. Values and scales share one
  constant resource. Sharing scaled resources between graph and compute
  segments and scaled alias groups remain unsupported.

### Breaking Changes

- Removed the duplicate `model-converter` Python console-script alias. Use
  `model_converter` to run Model Converter from a pip installation.

### Bug Fixes

- Fixed tensor shape verification to reject unranked tensors and non-positive
  or dynamic dimensions in function signatures, intermediate values, and nested
  block arguments, even when optional input-name metadata is absent.
- Fixed unused model inputs being dropped during VGF serialization.

### Build, Packaging & Dependencies

- **Breaking build change.** Source builds now require CMake 3.31 or later
  and Ninja 1.11 or later. Standalone documentation builds also require
  CMake 3.31 or later.
- Updated the bundled LLVM patch to match the internal dependency, enabling
  block-scaled tensors and TOSA import version selection in public builds.
- Disabled optional LLVM zstd support by default to avoid linking wheels
  against host libraries that require a newer operating system version.
- Locked development and test dependencies with `uv.lock` in place of the
  requirements files.
- Added GCC code coverage reporting for native Linux unit-test and lit builds.
- Added explicit source and staged wheel modes so release wheels reuse validated
  native install trees without rebuilding them or modifying package sources.
- Raised the minimum supported Python version from 3.10 to 3.11.

## Version 0.11.0 – *Partitioning & Graph Constant Bindings*

### Converter & Toolchain

- Updated graph partitioning to keep eligible boundary rescale resources in
  narrower integer formats by rematerializing widening rescale operations inside
  graph partitions.
- Added `--disable-replicated-composites` to avoid emitting SPIR-V™ features
  that require `VK_EXT_shader_replicated_composites`.

### Build, Packaging & Developer Experience

- Raised the minimum supported Python version for the pip package from 3.8 to
  3.10.
- Updated Model Converter `--version` output to report the package version and
  include git revision and dependency revision information.
- Enabled building and installing Model Converter, including its native
  binaries, with `pip install .` from the repository root.

### Converter & Toolchain

- Added VGF serialization support for explicit graph constant bindings.

### Features
 - VGF file output now supports dynamic dimension sizes

## Version 0.10.0 – *Bespoke Ops, Partitioning & Toolchain Updates*

### Converter & Toolchain

- Added support for embedding Bespoke ops in graphs using the Arm® Experimental
  ML Operations instruction set, including TOSA custom-op lowering.
- Added data type narrowing passes, including i64-to-i32 narrowing.
- Updated custom shader and VGF metadata handling, including structured JSON
  parsing, sampler metadata, descriptor set preservation, and resource aliasing.
- Preserved passthrough graphs, global graph constants, and compute-safe graph
  partition assignments through lowering.
- Updated to tosa-tools 2026.05.0 and refreshed the related LLVM patch
  integration.

### Build, Packaging & Developer Experience

- Split binary and documentation build flows.
- Simplified Model Converter tests and reduced the converter's LLVM dependency
  surface.

### Bug Fixes

- Fixed partitioning and lowering issues around operand-order dependent leaf
  marking, zero-input/non-shader custom ops, SPIR-V™ pass ordering, and GraphARM
  interface binding assignment.

## Version 0.9.0 – *Datatype Support & Toolchain Rebase*

### Converter & Toolchain

- Added BF16 and FP8 (`fp8e4m3`, `fp8e5m2`) datatype support.
- Updated TOSA/SPIR-V™ enum handling and constant lowering, including support
  for inlined higher-rank constants.
- Updated LLVM integration for rebased branches and fixed related patching
  issues.

### Build, Packaging & Developer Experience

- Dependency change to use tosa-tools repository
- Updated console-script naming to match native binary behavior.
- Refreshed pre-commit dependencies and corrected developer-facing docs/tooling
  paths.

### Bug Fixes

- Fixed an LLVM patch bug in the converter toolchain.
- Fixed the README `tooling-requirements` path typo.

## Version 0.8.0 – *Toolchain Refresh & Packaging Expansion*

### Converter & Toolchain

- Switched the converter to use the new `tosa_tools` repository as dependency and
  refreshed the bundled LLVM/FlatBuffers revisions. This will need a repo tool sync.
- Updated unit tests and core conversion logic to match the new 'tosa_tools' dependency
  and behavior, keeping partitioning, type narrowing, and VGF serialization aligned
  with the refreshed MLIR updates.

### Build, Packaging & Developer Experience

- Modernized the pip package: switched to `pyproject.toml`, added the missing
  metadata, and fixed package naming/installation ordering issues that affected
  `--install`.
- Defaulted the build system to Ninja, refined the CMake packaging flow.
- Introduced `clang-tidy` configuration and streamlined cppcheck
  invocation/CLI integration (including build-script driven execution).

### Platform & Compliance

- Added Darwin targets for AArch64 to the pip packaging matrix.
- Refreshed SBOM data and adopted usage of `REUSE.toml`.

### Bug Fixes

- Fixed missing package version initialization and bad package naming in pip
  builds.
- Fixed SDK-root `--install` packaging failures and pip package exit-code
  propagation.

### Supported Platforms

The following platform combinations are supported:

- Linux - AArch64 and x86-64
- Windows® - x86-64
- Darwin - AArch64 (experimental)

---

## Version 0.7.0 – *Initial Public Release*

## Purpose

Converts **TOSA models** into **VGF files** with embedded SPIR-V™ modules, constants and metadata.

## Features

### Input Format Support

- **TOSA FlatBuffers**: Direct conversion from binary TOSA FlatBuffer files
- **TOSA MLIR bytecode**: Conversion from compiled MLIR bytecode format
- **TOSA MLIR textual format**: Support for human-readable MLIR text files

### Output Capabilities

- **VGF file generation**: Primary output format containing SPIR-V™ modules and
  constants for ML extensions in Vulkan®
- **TOSA FlatBuffer passthrough**: Generate TOSA FlatBuffers from input without
  conversion for validation, optimization and debugging

### Model Validation & Analysis

- **Tensor shape validation**: Ensures all tensors are ranked with fixed,
  non-dynamic shapes
- **Dynamic tensor detection**: Program exits with error if dynamic tensors are
  detected
- **Model integrity checking**: Validates input model structure and
  compatibility
- **Type narrowing**: Support type narrowing from fp32 to fp16

### Integration & Workflow

- **ML SDK for Vulkan® integration**: Seamless integration as part of the
  complete ML SDK workflow
- **VGF Dump Tool compatibility**: Generated VGF files work with VGF library
  tools for JSON scenario template creation
- **Scenario Runner support**: Output files compatible with ML SDK Scenario
  Runner for SPIR-V™ module dispatch to Vulkan®

### Command Line Interface

- **Flexible input/output options**: Simple command-line interface with
  customizable input and output paths
- **Format detection**: Automatic detection of input format type
- **Help and documentation**: Built-in help system with usage examples

## Platform Support

The following platform combinations are supported:

- Linux - X86-64
- Windows® - X86-64

---
