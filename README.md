# Neural MOM6

**How can we run a global Earth system model entirely on GPUs, from weather forecasts to long-term climate projections, while keeping every numerical decision open to inspection?**

The heat stored in the upper ocean can fuel a hurricane over a few days. Over decades, the ocean takes up heat and redistributes it around the planet. An Earth system model connects these timescales by simulating how the ocean, atmosphere, land and sea ice exchange energy, water and momentum.

As AI becomes more capable, we can use it to improve how models represent processes too small to resolve directly, such as turbulent mixing. But a model can predict surface temperature accurately while moving the wrong amount of heat into deeper water. A small error repeated over millions of steps can distort a climate projection.

Our goal is a **GPU-native, differentiable and formally verified Earth system model**. Differentiability would let us trace how a change in a learned mixing rule affects a forecast and train that rule within the running simulation. Formal verification would let us prove specific properties of the computation, such as whether heat lost by one layer reaches its neighbors after accounting for external sources and rounding. Comparing predictions with observations answers a different question. We need both.

**Why open source?** Researchers should be able to follow a result from the equations and learned components through the GPU code to the tests and proofs. With those pieces available, independent teams can reproduce experiments, challenge assumptions and improve the model together.

We are starting with the ocean. This independent project translates algorithms from [NOAA-GFDL MOM6](https://github.com/NOAA-GFDL/MOM6) into CUDA C++. We are preparing an open-source release in stages. This preview includes a working vertical reconstruction example and numerical tests. The global ocean experiment below used a separate development build. Our ongoing research focuses on higher-resolution simulations, online training and formal verification.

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

1. **Run global Earth system models on GPUs for weather and climate applications.** We start with the ocean because it stores and redistributes heat. Upper-ocean conditions can influence weather weeks ahead, making them important for subseasonal forecasts. Over decades, ocean heat uptake shapes how quickly the climate warms.
2. **Validate simulations against observations and benchmark them against state-of-the-art ocean and Earth system models.** First, compare GPU results with the original Fortran MOM6 under identical forcing. As we couple the ocean to the atmosphere, land and sea ice, compare subseasonal forecast skill, ocean heat uptake and long-term climate variability across models and observations.
3. **Make the ocean model differentiable.** Compute and test gradients through the solver and use them to train neural parameterizations online as the simulation evolves.
4. **Develop formal proofs for the ocean model.** Use Lean 4 to prove how individual numerical updates combine to conserve water, heat and salt across a full model timestep, accounting for external sources, sinks and GPU rounding errors.
5. **Build a coupled global climate model.** Connect the ocean, sea ice, atmosphere and land so that each component responds to changes in the others through exchanges of energy, water and momentum.

See [source attribution](NOTICE.md) and the [Apache 2.0 license](LICENSE). Reports with a small input, expected value, compiler version and observed result are welcome.
