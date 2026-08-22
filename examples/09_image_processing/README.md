# Image Processing Pipeline

The image command accepts binary `P6` PPM RGB images and binary `P5` PGM grayscale images. The GPU pipeline supports:

- RGB → grayscale conversion
- brightness adjustment
- contrast adjustment
- optional 3×3 sharpening
- Gaussian blur
- Sobel edge magnitude
- thresholding

The final edge image is written as PGM and compared element-for-element with the CPU pipeline within floating-point tolerance.

```bash
cuda_xlab image --input input.ppm --output-image output.pgm --brightness 8 --contrast 1.1 --sharpen --threshold 80
```
