# Source attribution

Neural MOM6 is an independent research project. No NOAA or GFDL endorsement is implied.

The CUDA C++ column code adapts algorithms in the [MOM6 ALE directory](https://github.com/NOAA-GFDL/MOM6/tree/d68539668b7014bc284a1d1a14c4c415a84c79ce/src/ALE) from the NOAA-GFDL MOM6 project and its contributors, under the Apache License 2.0.

The reference files are Recon1d_PCM.F90, Recon1d_PLM_CW.F90, Recon1d_PLM_WLS.F90, Recon1d_PLM_hybgen.F90, Recon1d_PPM_CW.F90, Recon1d_PPM_CWK.F90 and Recon1d_PPM_H4_2019.F90.

The translation uses zero-based indexing, caller-owned column storage and C++ templates shared between host and device. The tests use synthetic columns. Development included AI-assisted translation and test generation. This repository is maintained separately from upstream MOM6.
