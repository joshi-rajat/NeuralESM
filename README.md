# Neural MOM6

**How can we run a global Earth system model entirely on GPUs, from weather forecasts to long-term climate projections, while keeping every numerical decision open to inspection?**

The heat stored in the upper ocean can fuel a hurricane over a few days. Over decades, the ocean takes up heat and redistributes it around the planet. An Earth system model connects these timescales by simulating how the ocean, atmosphere, land and sea ice exchange energy, water and momentum.

One place AI can help is in estimating the effects of processes that happen on scales too small for a global model to capture directly. Take ocean mixing, for example. A model might get the surface temperature right today and still send too much heat into deeper water. If that keeps happening, it can change how much warming the model projects decades from now.

Our goal is a **GPU-native, differentiable and formally verified Earth system model**. Differentiability would let us measure how changes in any part of the Earth system model affect its predictions and use that information to train neural components as the simulation runs.

In the ocean mixing example, we could use formal verification to prove that the heat one layer loses through mixing equals the heat other layers gain, within a known rounding error. But even a model that conserves heat can move it too quickly or too slowly. That’s why we also compare simulated temperatures with measurements at different depths over time. Those observations help us judge whether the model captures how quickly heat spreads through the ocean.

**Why open source?** If two models give different forecasts, researchers need a way to find out why. Sharing the code, model settings and tests lets other teams rerun an experiment, change one assumption at a time and see how it affects the result. They can then share what they learn and contribute improvements that everyone can test.

Here we are starting with the ocean. This independent project translates algorithms from [NOAA-GFDL MOM6](https://github.com/NOAA-GFDL/MOM6) into CUDA C++. We are preparing an open-source release in stages. This preview includes a working vertical reconstruction example and numerical tests. The global ocean experiment below used a separate development build. Our ongoing research focuses on higher-resolution simulations, online training and formal verification.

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

## Research vision

Our aim is to build an open-source, GPU-native Earth system model for weather forecasting, subseasonal prediction and long-term climate projections.

1. **Run the global Earth system model on GPUs.** Develop a common computational framework for the atmosphere, ocean, sea ice and land. Our first milestone is a CUDA C++ implementation of MOM6.
2. **Validate the model against observations and benchmark it against state-of-the-art Earth system models.** Evaluate how well it predicts extreme weather and seasonal rainfall, represents exchanges of heat and water, and reproduces long-term climate variability.
3. **Make the Earth system model differentiable.** Trace how changes in one component affect predictions across the coupled system. Use those gradients to train neural parameterizations online as the simulation evolves.
4. **Formally verify the Earth system model.** Use Lean 4 to prove that numerical updates and exchanges between components respect physical conservation laws, accounting for external sources, sinks and rounding errors on GPUs.
5. **Connect weather and climate through a fully coupled global simulation.** Study how feedbacks among the atmosphere, ocean, sea ice and land shape events from week-long heat waves to decades of climate change.

See [source attribution](NOTICE.md) and the [Apache 2.0 license](LICENSE). Reports with a small input, expected value, compiler version and observed result are welcome.
