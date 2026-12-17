# slm-distortion

[![tests](https://github.com/rarekolesar-cyber/slm-distortion/actions/workflows/tests.yml/badge.svg)](https://github.com/rarekolesar-cyber/slm-distortion/actions/workflows/tests.yml)

Predict how a metal part will warp in laser powder bed fusion (SLM, LPBF), and get an STL corrected in the opposite direction. Plain Python, no commercial solver.

![Demo bracket, predicted distortion before and after compensation](docs/preview.png)

## How it works

1. The STL is turned into voxels and built up in groups of layers.
2. Every new group shrinks by a given inherent strain while the plate holds the bottom.
3. The part is released from the plate and springs back.
4. With `--compensate`, the shape is moved against the error and solved again.

Elements are 8 node hexahedra with incompatible modes, so thin walls are not too stiff in bending.

## Install

Python 3.10 or newer. From a copy of this repository:

```
pip install .
```

## Use

The part must stand on the plate with its lowest Z. Units are millimetres and MPa.

```
slm-distortion part.stl
slm-distortion part.stl --voxel 1.5 --layer 3 --compensate 2
```

This writes `part_predicted.stl`, `part_compensated.stl` and `part_distortion.json`.

Demo part:

```
python examples/make_example.py bracket.stl
slm-distortion bracket.stl --compensate 2
```

On this bracket the largest calculated deviation drops from 0.154 mm to 0.007 mm. That is a result inside the model, not a measurement on a printed part.

## Calibrate first

The default strains (-0.003 in the layer plane, -0.005 along the build) are assumptions for Ti6Al4V. They depend on your machine, material and parameters.

1. Run `slm-distortion --calibration` and print the resulting cantilever.
2. Cut the thin teeth and measure how much the free end rises, in mm.
3. Run `slm-distortion --calibration --measured 1.2` with your value. It prints corrected strains to use with `--eps-xy` and `--eps-z`.

## Limits

* **Not validated against printed parts yet.** Measurements are very welcome.
* Linear elastic. There is no yielding, so stresses near or above the yield strength are too high, and distortion can be off there.
* Compensation does not correct the bottom face, because it stays flat on the plate. Its flatness after release is reported separately, and deviation figures leave the bottom out.
* Supports, heat treatment and scan strategy are not modelled.
* Memory and time grow quickly with smaller voxels. Start coarse.

## Tests

```
pip install -e ".[test]"
pytest
```

The element is checked against beam theory, a bimetal strip and free shrinkage.

## Contributing

Issues and pull requests are welcome, above all measured distortion of real parts with machine, material and parameters.

## License

MIT, see [LICENSE](LICENSE). Made by Rare Kolesar, https://rarekolesar.com/en/
