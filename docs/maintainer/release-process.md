# Cutting a release

This fork ships Windows only. Two workflows cover the whole process, and both are GPU-free on the
hosted runner: they prove the tree configures, compiles, links and packages, while kernel
correctness still comes from running the result on a card.

| Workflow | Trigger | What it does |
|---|---|---|
| [`Checks`](../../.github/workflows/checks.yml) | push to `main`, pull request, manual | byte-compiles the Python tooling, runs `tests/launcher`, parses every `scripts/*.ps1` |
| [`Windows release`](../../.github/workflows/windows-release.yml) | `v*` tag, manual with `package` | builds and packages one archive per compute architecture |

## The two architectures

There is no per-card build. The engine selects a card's device profile at run time, so one binary
per compute architecture covers a whole generation:

| CMake architecture | Archive | Cards |
|---|---|---|
| `89` | `ninfer-windows-x64-cuda<ver>-sm89-<rev>.7z` | RTX 40 series (4080 SUPER, 4090, 4070 …) |
| `120a` | `ninfer-windows-x64-cuda<ver>-sm120a-<rev>.7z` | RTX 50 series (5060 Ti, 5080, 5090 …), RTX PRO Blackwell |

`120a` needs CUDA 13.1 or newer (13.2.0 and 13.2.1 are excluded); the workflow installs 13.4.

## What the release job does

1. Checks out the tree and the vcpkg revision pinned by `vcpkg.json`'s `builtin-baseline`, then
   bootstraps it. The vcpkg binary cache is restored from `actions/cache`, so only a changed
   dependency list rebuilds ffmpeg/zstd/zlib.
2. Configures `build-sm89` or `build-sm120a` with the vcpkg toolchain, `cl` as the host compiler and
   the installed `nvcc`, then builds the `ninfer` and `ninfer-serve` targets.
3. Packages with [`scripts/package-release.ps1`](../../scripts/package-release.ps1), pointed at the
   build tree through `NINFER_BUILD_ROOT`. The script reads the CUDA version and architecture label
   from the build's `CMakeCache.txt` and the version stamp from `generated/ninfer_build_id.h`, then
   writes `dist/<product>.7z` plus `dist/SHA256SUMS-<product>.txt`.
4. Uploads both files as a workflow artifact, and on a `v*` tag attaches them to the GitHub release
   (`gh release create` when the tag has none yet).

Tag the release with the version the build stamps (`NINFER_VERSION`); the packager refuses a
mismatch.

## Local equivalent

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 ^
  -DCMAKE_TOOLCHAIN_FILE=<vcpkg>\scripts\buildsystems\vcpkg.cmake ^
  -DVCPKG_TARGET_TRIPLET=x64-windows ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_CUDA_HOST_COMPILER=cl ^
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe" ^
  -DBUILD_TESTING=OFF -DNINFER_BUILD_APPS=ON
cmake --build build-sm89 -j 16 --target ninfer ninfer-serve
set NINFER_BUILD_ROOT=%cd%\build-sm89
pwsh -NoProfile -File scripts\package-release.ps1
```

## What this fork does not ship

No Linux build, no container image, and none of the upstream object-cache/sharded-compile
machinery: `native-linux.yml`, `native-release.yml`, `native-windows.yml`, `docker.yml`, `ci.yml`,
`master.yml` and `.github/scripts/` were removed with the rest of the upstream CI. A Windows
checkout of this branch keeps its two workflows and nothing else.
