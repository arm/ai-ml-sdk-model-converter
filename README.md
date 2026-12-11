# ML SDK Model Converter

The ML SDK Model Converter is a command line application that translate TOSA ML
Models to VGF files. A VGF file is a model file containing SPIR-V™ modules and
constants that are required to execute the model through the ML extensions for
Vulkan®. The ML SDK Model Converter supports several different TOSA encodings
as inputs:

- TOSA FlatBuffers
- TOSA MLIR bytecode
- TOSA MLIR textual format

The ML SDK Model Converter can also produce TOSA FlatBuffers from its input,
without lowering the model to SPIR-V™ or packaging it as VGF. Common input
preparation, including type narrowing, still applies.

You can also use the ML SDK Model Converter to check that all tensors specified
in the input model are ranked and have fixed, non-dynamic shapes. If a dynamic
tensor is detected, the program will exit with an error.

The suggested workflow for this tool as part of the ML SDK for Vulkan® is:

1. A TOSA MLIR file is converted to a VGF file using the ML SDK Model Converter
   (this project).
2. The generated VGF file and VGF library VGF Dump Tool is used to create a
   JSON scenario template file. The template file is edited with the correct
   filenames and paths.
3. Using the generated VGF file and scenario file, the ML SDK Scenario Runner
   then dispatches the contained SPIR-V™ modules to the ML extensions for
   Vulkan®.

## Cloning the repository

To clone the ML SDK Model Converter as a stand-alone repository, you can use
regular git clone commands. However, for better management of dependencies and
to ensure everything is placed in the appropriate directories, we recommend
using the `git-repo` tool to clone the repository as part of the ML SDK for
Vulkan® suite. [Repo tool](https://gerrit.googlesource.com/git-repo).

For a minimal build and to initialize only the ML SDK Model Converter and its
dependencies, run:

```bash
repo init -u https://github.com/arm/ai-ml-sdk-manifest -g model-converter
```

Alternatively, to initialize the repo structure for the entire ML SDK for
Vulkan®, including the ML SDK Model Converter, run:

```bash
repo init -u https://github.com/arm/ai-ml-sdk-manifest -g all
```

After the repo is initialized, you can fetch the contents with:

```bash
repo sync --no-clone-bundle
```

### Cloning on Windows®

To ensure nested submodules do not exceed the maximum long path length, you must
enable long paths on Windows®, and you must clone close to the root directory
or use a symlink. Make sure to use Git for Windows®.

Using **PowerShell**:

```powershell
Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
git config --global core.longpaths true
git --version # Ensure you are using Git for Windows, for example 2.50.1.windows.1
git clone <git-repo-tool-url>
python <path-to-git-repo>\git-repo\repo init -u <manifest-url> -g all
python <path-to-git-repo>\git-repo\repo sync --no-clone-bundle
```

Using **Git Bash**:

```powershell
cmd.exe "/c reg.exe add \"HKLM\System\CurrentControlSet\Control\FileSystem"" /v LongPathsEnabled /t REG_DWORD /d 1 /f"
git config --global core.longpaths true
git --version # Ensure you are using the Git for Windows, for example 2.50.1.windows.1
git clone <git-repo-tool-url>
python <path-to-git-repo>/git-repo/repo init -u <manifest-url> -g all
python <path-to-git-repo>/git-repo/repo sync --no-clone-bundle
```

After the sync command completes successfully, you can find the ML SDK Model
Converter in `<repo_root>/sw/model-converter/`. You can also find all the
dependencies required by the ML SDK Model Converter in
:`<repo_root>/dependencies/`.

## Building the ML SDK Model Converter from source

The build system must have:

- C/C++ 17 compiler: GCC or Clang on Linux, Clang on Darwin, or MSVC on
  Windows®.
- CMake 3.31 or later.
- Ninja 1.11 or later.
- Python 3.11 or later and `uv` 0.13.4. Test and tooling dependencies are
  declared in `pyproject.toml` and locked in `uv.lock`.

The following dependencies are also needed:

- [LLVM](https://github.com/llvm/llvm-project).
- [TOSA Tools](https://gitlab.arm.com/tosa/tosa-tools).

For the preferred dependency versions see the manifest file.

Model Converter C++ targets are built without exceptions. The build enforces
`-fno-exceptions` for GCC and Clang, and disables exceptions for MSVC. Report
errors through return values and diagnostics when contributing C++ code.

Release builds enable link-time optimization (LTO) for the converter and
bundled dependencies by default when the toolchain supports it. To disable
LTO, configure CMake with `-DMODEL_CONVERTER_ENABLE_LTO=OFF`.

## Building with the script

Arm® provides a python build script to make build configuration options easily
discoverable. When the script is run from a git-repo manifest checkout, the
script uses default paths and does not require any additional arguments.
Otherwise the paths to the dependencies must be specified.

To build on Linux, run:

```bash
SDK_PATH="path/to/sdk"
python3 ${SDK_PATH}/sw/model-converter/scripts/build.py -j $(nproc) \
    --vgf-lib-path ${SDK_PATH}/sw/vgf-lib \
    --flatbuffers-path ${SDK_PATH}/dependencies/flatbuffers \
    --tosa-tools-path ${SDK_PATH}/dependencies/tosa-tools \
    --external-llvm ${SDK_PATH}/dependencies/llvm-project
```

To build on Windows®, run:

```powershell
$env:SDK_PATH="path\to\sdk"
$cores = [System.Environment]::ProcessorCount
python3 "$env:SDK_PATH\sw\model-converter\scripts\build.py" -j $cores `
    --vgf-lib-path "$env:SDK_PATH\sw\vgf-lib" `
    --flatbuffers-path "$env:SDK_PATH\dependencies\flatbuffers" `
    --tosa-tools-path "$env:SDK_PATH\dependencies\tosa-tools" `
    --external-llvm "$env:SDK_PATH\dependencies\llvm-project"
```

If the components are in their default locations, it is not necessary to specify
the `--vgf-lib-path`, `--flatbuffers-path`, `--tosa-tools-path`, and
`--external-llvm` options.

Tests can be enabled and run with `--test` and linting by `--lint`. Install
their Python dependencies with:

```bash
uv sync --locked --no-install-project --no-default-groups --group test --group tooling
```

Run build commands with `uv run --no-sync python scripts/build.py` to use the
locked environment.

To build documentation without configuring or compiling Model Converter, use a
separate CMake build directory. CMake, Ninja, and the locked tooling environment
are required. Documentation uses committed SVG diagrams:

```bash
uv sync --locked --no-install-project --no-default-groups --group tooling
uv run --no-sync cmake -S docs -B build-docs -G Ninja
cmake --build build-docs
```

Open `build-docs/docs/out/index.html` to view the result. Keep `build-docs`
separate from the native build directory. The native build wrapper no longer
builds documentation.

You can install the project build artifacts into a specified location by passing
the option `--install` with the required path.

Linux Release installs strip the converter executable to reduce native archive
and wheel sizes. The build directory retains the executable with symbols. To
keep the symbols in a CMake install, configure with
`-DMODEL_CONVERTER_STRIP_INSTALL=OFF`.

To create an archive containing the build artifacts, pass the `--package-type`
option with an archive type such as `zip` or `tgz`. Use `--package-dir` to
choose where the archive is written; by default, packages are written to the
build directory.

For more information, see the help output:

```bash
python3 scripts/build.py --help
```

## Code coverage

Sync the locked test and tooling dependencies, then run the unit and lit tests on
Linux with GCC coverage instrumentation:

```bash
uv sync --locked --no-install-project --no-default-groups --group test --group tooling
uv run --no-sync python scripts/build.py --coverage --build-dir build-coverage
```

The coverage command writes a detailed HTML report to
`build-coverage/coverage/index.html` and a machine-readable JSON summary to
`build-coverage/coverage/summary.json`. Coverage is collected for Model
Converter sources; tests, LLVM, and bundled dependencies are excluded.

## Usage

To generate a VGF file, run:

```bash
./build/model-converter --input ${INPUT_TOSA} --output ${OUTPUT_VGF}
```

The optional `--target-tosa-version` argument accepts a supported TOSA SPIR-V
instruction-set import name, for example
`--target-tosa-version=TOSA.001000.1`. Omitting it or supplying an empty value
sets no target version. Unsupported names are rejected during SPIR-V compilation.
The option is ignored when producing TOSA FlatBuffer output.

During VGF generation, the converter selects the oldest sufficient TOSA import
for each generated SPIR-V module and rejects graphs that require a newer import
than the target. The target is a ceiling: targeting `TOSA.1x.1` still produces
`TOSA.001000.1` when that is sufficient. Modules without TOSA operations receive
no TOSA import.

To generate a TOSA flatbuffer file, run:

```bash
./build/model-converter --tosa-flatbuffer --input ${INPUT_TOSA} --output ${OUTPUT_TOSA_FB}
```

To lower TOSA custom operations through the Arm.ExperimentalMLOperations CALL extended instruction, provide a domain to Opcode mapping:

```bash
./build/model-converter --input ${INPUT_TOSA} --output ${OUTPUT_VGF} \
    --custom-op-domain-to-opcode com.example.accel:42
```

The `com.arm.bespoke` domain is reserved for Opcode 0 and must be enabled with `--enable-bespoke`:

```bash
./build/model-converter --input ${INPUT_TOSA} --output ${OUTPUT_VGF} --enable-bespoke
```

For more information, see the help output:

```bash
./build/model-converter --help
```

## PyPI

The ML SDK Model Converter is available on PyPI as the [ai-ml-sdk-model-converter](https://pypi.org/project/ai-ml-sdk-model-converter) package.

Install the published package:

```bash
pip install ai-ml-sdk-model-converter==0.12.0
```

To build and install the host executable from an ML SDK checkout, run from this
repository root:

```bash
pip install .
```

## Known Limitations

- Usage of the `patches/llvm.patch` file is temporary until the required changes
  can be upstreamed to main LLVM Project

## License

The ML SDK Model Converter is distributed under the software licenses in
LICENSES directory.

## Trademark notice

Arm® is a registered trademark of Arm Limited (or its subsidiaries) in the US
and/or elsewhere.

Khronos® and Vulkan® are registered trademarks, and SPIR-V™ is a trademark of
[The Khronos Group Inc.](https://www.khronos.org/legal/trademarks/).
