# Zero-Dependency Pure-C 12-Corner QR Homography

`qr_rectify.h` and `qr_rectify.c` implement a standalone C99 perspective rectification routine for $256 \times 256$ grayscale QR crops:

1. Connected-component nesting hierarchy extraction to locate the three 1:1:3:1:1 finder patterns;
2. Straight-line fitting along outer finder borders (excluding rounded vertices) to obtain 12 corner coordinates;
3. Normalized Direct Linear Transform (DLT) least-squares planar homography against the canonical 12-corner template;
4. Bilinear warp onto an upright $290 \times 290$ grid ($10$ pixels per module plus quiet zone).

No external libraries beyond the C standard library and `libm` are required, allowing direct integration into 32-bit `musl` embedded services without OpenCV or C++ exceptions.

## Build Check

```bash
gcc -O2 -std=c99 -Wall -Wextra -c qr_rectify.c -o qr_rectify.o -lm
```
