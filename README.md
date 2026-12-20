# Softvector

This project targets functional simulation of Vector Processing Units (VPUs). It wraps highly abstracted vector arithmetic functions around a target-specific interface.

Softvector mainly focuses on the RISC-V Vector (RVV) instruction set and was built as a support library for the [Extendable Translating Instruction Set Simulator (ETISS)](https://github.com/tum-ei-eda/etiss).

The CMake project builds a shared library containing generic RISC-V helper/soft functions for the RVV instruction set, i.e. either:

- `soft`: A high-level implementation, with tests against a reference model.
- `ETISS`: Support functions that allow for more efficient and convenient vector computations to be used with the ETISS.

# Getting Started

## Requirements

- CMake >= v3.15
- Graphviz + Doxygen (for documentation generation)

## Build:

Create Build directory:

```
mkdir build
```

Change to the created directory:

```
cd build
```

Configure the build system. Replace `<target>` with either `ETISS` or `soft`. Statements in `[ .. ]` are optional:

```
cmake .. -DTARGET_NAME=<target> -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX:PATH=`pwd`/installed [-DSOFTVECTOR_BUILD_TESTS=ON] [-DSOFTVECTOR_SANITIZE=address,undefined]
```

Build the project:

```
make
```

(Build the source file documentation):

```
make doc
```

## Test

With `-DSOFTVECTOR_BUILD_TESTS=ON`, the tests run with

```
ctest --output-on-failure
```

`softvector-test` (`test/target/riscv/vector`) checks every instruction of the C interface against a reference model written from the specification. For each instruction, it draws random configurations (SEW, LMUL, VLEN, vl, vstart, masking, XLEN, FLEN, rounding mode) and operands biased to edge values, runs the instruction and compares the whole state with the reference: the vector registers, the x and f registers, the return value (vxsat, or 1 for an illegal SEW) and the softfloat exception flags. The floating-point references are scalar softfloat operations. ctest runs one test per chapter of the specification; the driver also runs them directly:

```
softvector-test [--seed N] [--iterations N] [vtype|integer|fixed_point|floating_point|reduction|mask|permutation|load_store ...]
```

A failure prints the instruction, its configuration, its registers and the first difference. `-DSOFTVECTOR_SANITIZE=address,undefined` builds the library and the tests with AddressSanitizer and UndefinedBehaviorSanitizer, as one of the CI jobs does.

`matrix-test` checks the matrix extension (`softmatrix.cpp`).

## Licensing and Copyright

See the separate LICENSE file to determine your rights and responsibilities for using SoftVector.

## User Documentation

The documentation is optionally built with SoftVector and can be found in `build/doc/html/index.html`.
