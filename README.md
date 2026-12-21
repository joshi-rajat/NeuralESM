# Neural MOM6

**Climate modeling on GPUs · Research preview**

How can we move a climate model onto GPUs while keeping its numerical decisions open to inspection? We are starting with the ocean, translating selected algorithms from [NOAA-GFDL MOM6](https://github.com/NOAA-GFDL/MOM6) into CUDA C++ and testing the resulting computations.

This independent project is under active development. The public code currently covers one small part of the ocean model. A global driver, trained neural components and end-to-end gradients are outside this release.

## Run a vertical reconstruction test

Ocean models store tracer concentrations as layer averages. When layer boundaries move, the model needs an estimate of the concentration over just part of a layer. The [column routines](src/reconstruction.cuh) evaluate constant, linear and parabolic profiles and compute their averages over a specified interval.

For example, a linear profile rising from 1 to 3 has a mean of 2. Its two equal halves have means of 1.5 and 2.5. The [test](tests/reconstruction.cu) checks this example, curved profiles, storage bounds and selected consistency checks across seven scheme variants. The test supplies the nonconstant profiles' edge values. It does not implement the entire remapping procedure.

On an NVIDIA A100 with the CUDA toolkit, run from the repository root

```sh
nvcc -std=c++17 -O2 -arch=sm_80 --fmad=false --prec-div=true --ftz=false tests/reconstruction.cu -o recon-test
./recon-test && echo PASS
```

For another GPU, select its architecture. A C++17 compiler can also exercise the same arithmetic without CUDA.

```sh
c++ -std=c++17 -O2 -ffp-contract=off -x c++ tests/reconstruction.cu -o recon-test
./recon-test && echo PASS
```

The GPU test uses one thread to check the formulas. It is unsuitable for timing throughput. The parabolic `dfdx` method retains the source sign convention and can differ from the derivative of `f`. Do not use it as an automatic differentiation rule.

## Global experiment in development


A separate development build ran 30 simulated days on an NVIDIA A100 using a nominal 1° ocean grid with 360 × 210 horizontal cells and 50 levels. Between days 1 and 30, the global mean changed by −0.045 °C while the spatial root-mean-square change was 0.806 °C. Regional changes can cancel in the global mean.

The experiment includes model spin-up and cannot establish climate accuracy or agreement with the reference model. The example above cannot reproduce the global run. The quarter-degree OM4 experiment is separate.

## Research roadmap

1. Integrate the ocean solver with prescribed atmospheric forcing. Check water, heat and salt budgets and restart consistency.
2. Compare the GPU solution against the pinned reference and document numerical differences.
3. Test gradients through the solver before training parameterizations online. Develop formal proofs for explicitly stated numerical properties.
4. Extend the framework to sea ice and an interactive atmosphere.

See [source attribution](NOTICE.md) and the [Apache 2.0 license](LICENSE). Reports with a small input, expected value, compiler version and observed result are welcome.
