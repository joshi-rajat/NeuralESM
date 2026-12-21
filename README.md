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

## 30 days of global ocean dynamics on a GPU

Our CUDA C++ development build completed **30 simulated days of global ocean circulation** on a single NVIDIA A100. The Global ALE configuration used a nominal 1° grid with 360 × 210 horizontal cells and 50 vertical layers.

How much can the ocean surface change in a month? During this initial spin-up, the area-weighted global mean surface temperature fell by just **0.045 °C** from day 1 to day 30. Yet the root-mean-square change across the ocean surface reached **0.806 °C**. Regional warming and cooling largely offset each other in the global average.

This run gives us a starting point for testing how well the GPU solver conserves water, heat and salt as we move to finer grids and longer simulations.

## Research roadmap

1. **Run the global ocean on GPUs.** Drive the ocean model with prescribed atmospheric forcing. Track water, heat and salt budgets and check that restarting a simulation preserves its trajectory.
2. **Benchmark against state-of-the-art ocean models.** Start with the original Fortran implementation of MOM6. Use the same initial conditions and atmospheric forcing to compare ocean currents, temperature, salinity and heat transport across simulations.
3. **Make the ocean model differentiable.** Compute and test gradients through the solver and use them to train neural parameterizations online as the simulation evolves.
4. **Develop formal proofs for the ocean model.** Use Lean 4 to prove how individual numerical updates combine to conserve water, heat and salt across a full model timestep, accounting for external sources, sinks and GPU rounding errors.
5. **Build a coupled global climate model.** Connect the ocean, sea ice, atmosphere and land so that each component responds to changes in the others through exchanges of energy, water and momentum.

See [source attribution](NOTICE.md) and the [Apache 2.0 license](LICENSE). Reports with a small input, expected value, compiler version and observed result are welcome.
