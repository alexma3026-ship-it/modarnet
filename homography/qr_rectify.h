/*
 * Version 1 QR perspective from the three finder patterns (C port of
 * calc16/finders.py, no OpenCV). zxing-cpp extrapolates the fourth corner of a
 * version 1 symbol as a parallelogram; under keystone the far corner drifts.
 * Here the 12 outer finder corners give a least-squares homography.
 */
#ifndef QR_RECTIFY_H
#define QR_RECTIFY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QR_RECT_MODULES 21
#define QR_RECT_PIX 10 /* 5 and 8 lose reads on blurred inputs (zxing's binarizer) */
#define QR_RECT_QZ 4
#define QR_RECT_SIDE ((QR_RECT_MODULES + 2 * QR_RECT_QZ) * QR_RECT_PIX)

/* h[9], row major: module coordinates (0..21) -> image pixels. 1 if found. */
int qr_finder_homography(const uint8_t* gray, int w, int h, double* hom);

/* Warp to QR_RECT_SIDE x QR_RECT_SIDE, QR_RECT_PIX per module, white quiet
 * zone. 1 if the finders were found (out written), else 0. */
int qr_rectify(const uint8_t* gray, int w, int h, uint8_t* out);

#ifdef __cplusplus
}
#endif

#endif
