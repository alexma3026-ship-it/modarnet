/*
 * See qr_rectify.h. Steps, as finders.py:
 *   Otsu; label dark pixels (8-connected) and light pixels (4-connected);
 *   a finder is a dark component that encloses a light one that encloses a
 *   dark one; its quad is the four extreme pixels of the outer component;
 *   pick top-left / top-right / bottom-left by right angle and equal arms;
 *   snap the 12 corners to their module coordinates; least-squares homography.
 * The enclosing component of a bounded component is the one holding the pixel
 * just above its first pixel in raster order (8/4 connectivity duality).
 */
#include "qr_rectify.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MAX_CAND 64
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    double quad[4][2];
    double cen[2];
    double area;
} Finder;

static int Otsu(const uint8_t* p, int n)
{
    int hist[256];
    double sum = 0.0;
    double sumB = 0.0;
    double best = -1.0;
    int wB = 0;
    int t;
    int thresh = 0;

    memset(hist, 0, sizeof(hist));
    for (t = 0; t < n; t++) {
        hist[p[t]]++;
    }
    for (t = 0; t < 256; t++) {
        sum += (double)t * hist[t];
    }
    for (t = 0; t < 256; t++) {
        int wF;
        double mB;
        double mF;
        double var;
        wB += hist[t];
        if (wB == 0) {
            continue;
        }
        wF = n - wB;
        if (wF == 0) {
            break;
        }
        sumB += (double)t * hist[t];
        mB = sumB / wB;
        mF = (sum - sumB) / wF;
        var = (double)wB * (double)wF * (mB - mF) * (mB - mF);
        if (var > best) {
            best = var;
            thresh = t;
        }
    }
    return thresh;
}

static int Find(int* parent, int x)
{
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static void Union(int* parent, int a, int b)
{
    a = Find(parent, a);
    b = Find(parent, b);
    if (a < b) {
        parent[b] = a;
    } else if (b < a) {
        parent[a] = b;
    }
}

/* Two-pass labelling; dark uses 8 neighbours, light 4. Returns the number of
 * labels; lab[i] in 0..n-1, labels numbered in raster order of first pixel. */
static int Label(const uint8_t* dark, int w, int h, int* lab, int* parent)
{
    int next = 0;
    int x;
    int y;
    int i;
    int* remap;

    for (y = 0; y < h; y++) {
        for (x = 0; x < w; x++) {
            int idx = y * w + x;
            int d = dark[idx];
            int l = -1;
            if (x > 0 && dark[idx - 1] == d) {
                l = lab[idx - 1];
            }
            if (y > 0 && dark[idx - w] == d) {
                if (l < 0) {
                    l = lab[idx - w];
                } else {
                    Union(parent, l, lab[idx - w]);
                }
            }
            if (d && y > 0) {
                if (x > 0 && dark[idx - w - 1]) {
                    if (l < 0) {
                        l = lab[idx - w - 1];
                    } else {
                        Union(parent, l, lab[idx - w - 1]);
                    }
                }
                if (x + 1 < w && dark[idx - w + 1]) {
                    if (l < 0) {
                        l = lab[idx - w + 1];
                    } else {
                        Union(parent, l, lab[idx - w + 1]);
                    }
                }
            }
            if (l < 0) {
                l = next;
                parent[next] = next;
                next++;
            }
            lab[idx] = l;
        }
    }
    remap = (int*)malloc(sizeof(int) * (size_t)(next > 0 ? next : 1));
    if (remap == NULL) {
        return -1;
    }
    for (i = 0; i < next; i++) {
        remap[i] = -1;
    }
    {
        int count = 0;
        for (i = 0; i < w * h; i++) {
            int r = Find(parent, lab[i]);
            if (remap[r] < 0) {
                remap[r] = count++;
            }
            lab[i] = remap[r];
        }
        next = count;
    }
    free(remap);
    return next;
}

/* Blur rounds the finder corners, so extreme pixels sit inside the true
 * corners. Fit a line (principal axis) to the outer boundary pixels of each
 * side, leaving out the 20% next to either corner, and intersect neighbouring
 * lines. Keeps the extreme-pixel corners if a side has too few pixels. */
static void RefineEdges(const int* lab, int w, int h, int id, int hole, const int* box, Finder* f)
{
    double s[4][6];
    double line[4][3];
    double q[4][2];
    double ang[4];
    int x;
    int y;
    int k;

    memset(s, 0, sizeof(s));
    for (k = 0; k < 4; k++) {
        ang[k] = atan2(f->quad[k][1] - f->cen[1], f->quad[k][0] - f->cen[0]);
    }
    for (y = box[1]; y <= box[3]; y++) {
        for (x = box[0]; x <= box[2]; x++) {
            int idx = y * w + x;
            int nb[4];
            int edge = 0;
            int t;
            double a;
            if (lab[idx] != id) {
                continue;
            }
            nb[0] = x > 0 ? lab[idx - 1] : -1;
            nb[1] = x + 1 < w ? lab[idx + 1] : -1;
            nb[2] = y > 0 ? lab[idx - w] : -1;
            nb[3] = y + 1 < h ? lab[idx + w] : -1;
            for (t = 0; t < 4; t++) {
                if (nb[t] != id && nb[t] != hole) {
                    edge = 1;
                }
            }
            if (!edge) {
                continue;
            }
            a = atan2(y - f->cen[1], x - f->cen[0]);
            for (k = 0; k < 4; k++) {
                int k1 = (k + 1) % 4;
                double ax = f->quad[k1][0] - f->quad[k][0];
                double ay = f->quad[k1][1] - f->quad[k][1];
                double len2 = ax * ax + ay * ay;
                double lo = ang[k];
                double hi = ang[k1];
                double aa = a;
                double tpar;
                if (hi < lo) {
                    hi += 2.0 * M_PI;
                }
                if (aa < lo) {
                    aa += 2.0 * M_PI;
                }
                if (aa < lo || aa >= hi || len2 < 1.0) {
                    continue;
                }
                tpar = ((x - f->quad[k][0]) * ax + (y - f->quad[k][1]) * ay) / len2;
                if (tpar >= 0.2 && tpar <= 0.8) {
                    s[k][0] += 1.0;
                    s[k][1] += x;
                    s[k][2] += y;
                    s[k][3] += (double)x * x;
                    s[k][4] += (double)y * y;
                    s[k][5] += (double)x * y;
                }
                break;
            }
        }
    }
    for (k = 0; k < 4; k++) {
        double n = s[k][0];
        double mx;
        double my;
        double theta;
        if (n < 3.0) {
            return;
        }
        mx = s[k][1] / n;
        my = s[k][2] / n;
        theta = 0.5 * atan2(2.0 * (s[k][5] / n - mx * my), (s[k][3] / n - mx * mx) - (s[k][4] / n - my * my));
        /* line a x + b y = c, (a, b) normal to the principal direction */
        line[k][0] = -sin(theta);
        line[k][1] = cos(theta);
        line[k][2] = line[k][0] * mx + line[k][1] * my;
    }
    for (k = 0; k < 4; k++) {
        int km = (k + 3) % 4;
        double det = line[km][0] * line[k][1] - line[km][1] * line[k][0];
        double dx;
        double dy;
        double span = (double)(box[2] - box[0] + 1);
        if (fabs(det) < 1e-6) {
            return;
        }
        q[k][0] = (line[km][2] * line[k][1] - line[km][1] * line[k][2]) / det;
        q[k][1] = (line[km][0] * line[k][2] - line[km][2] * line[k][0]) / det;
        dx = q[k][0] - f->quad[k][0];
        dy = q[k][1] - f->quad[k][1];
        if (dx * dx + dy * dy > 0.0625 * span * span) {
            return;
        }
    }
    for (k = 0; k < 4; k++) {
        f->quad[k][0] = q[k][0];
        f->quad[k][1] = q[k][1];
    }
}

/* Four extreme pixels of a component: farthest from the centroid, farthest
 * from that, then the farthest on each side of the line through both. */
static void QuadOf(const int* lab, int w, int h, int id, int hole, const int* box, Finder* f)
{
    double cx = 0.0;
    double cy = 0.0;
    double n = 0.0;
    double best;
    double p[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    double ang[4];
    int x;
    int y;
    int i;
    int j;

    for (y = box[1]; y <= box[3]; y++) {
        for (x = box[0]; x <= box[2]; x++) {
            if (lab[y * w + x] == id) {
                cx += x;
                cy += y;
                n += 1.0;
            }
        }
    }
    cx /= n;
    cy /= n;
    best = -1.0;
    for (y = box[1]; y <= box[3]; y++) {
        for (x = box[0]; x <= box[2]; x++) {
            double d;
            if (lab[y * w + x] != id) {
                continue;
            }
            d = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            if (d > best) {
                best = d;
                p[0][0] = x;
                p[0][1] = y;
            }
        }
    }
    best = -1.0;
    for (y = box[1]; y <= box[3]; y++) {
        for (x = box[0]; x <= box[2]; x++) {
            double d;
            if (lab[y * w + x] != id) {
                continue;
            }
            d = (x - p[0][0]) * (x - p[0][0]) + (y - p[0][1]) * (y - p[0][1]);
            if (d > best) {
                best = d;
                p[1][0] = x;
                p[1][1] = y;
            }
        }
    }
    {
        double ex = p[1][0] - p[0][0];
        double ey = p[1][1] - p[0][1];
        double hi = -1e30;
        double lo = 1e30;
        for (y = box[1]; y <= box[3]; y++) {
            for (x = box[0]; x <= box[2]; x++) {
                double s;
                if (lab[y * w + x] != id) {
                    continue;
                }
                s = ex * (y - p[0][1]) - ey * (x - p[0][0]);
                if (s > hi) {
                    hi = s;
                    p[2][0] = x;
                    p[2][1] = y;
                }
                if (s < lo) {
                    lo = s;
                    p[3][0] = x;
                    p[3][1] = y;
                }
            }
        }
    }
    (void)h;
    f->cen[0] = 0.0;
    f->cen[1] = 0.0;
    for (i = 0; i < 4; i++) {
        f->cen[0] += p[i][0] / 4.0;
        f->cen[1] += p[i][1] / 4.0;
    }
    for (i = 0; i < 4; i++) {
        ang[i] = atan2(p[i][1] - f->cen[1], p[i][0] - f->cen[0]);
    }
    for (i = 0; i < 4; i++) {
        for (j = i + 1; j < 4; j++) {
            if (ang[j] < ang[i]) {
                double t = ang[i];
                double t0 = p[i][0];
                double t1 = p[i][1];
                ang[i] = ang[j];
                ang[j] = t;
                p[i][0] = p[j][0];
                p[i][1] = p[j][1];
                p[j][0] = t0;
                p[j][1] = t1;
            }
        }
    }
    for (i = 0; i < 4; i++) {
        f->quad[i][0] = p[i][0];
        f->quad[i][1] = p[i][1];
    }
    RefineEdges(lab, w, h, id, hole, box, f);
    f->area = 0.0;
    for (i = 0; i < 4; i++) {
        j = (i + 1) % 4;
        f->area += f->quad[i][0] * f->quad[j][1] - f->quad[j][0] * f->quad[i][1];
    }
    f->area = fabs(f->area) * 0.5;
}

static int Candidates(const uint8_t* gray, int w, int h, Finder* out)
{
    int n = w * h;
    int t = Otsu(gray, n);
    uint8_t* dark = (uint8_t*)malloc((size_t)n);
    int* lab = (int*)malloc(sizeof(int) * (size_t)n);
    int* parent = (int*)malloc(sizeof(int) * (size_t)n);
    int count = 0;
    int labels;
    int i;
    int* first = NULL;
    int* up = NULL;
    int* border = NULL;
    int* box = NULL;

    if (dark == NULL || lab == NULL || parent == NULL) {
        goto done;
    }
    for (i = 0; i < n; i++) {
        dark[i] = gray[i] <= t ? 1 : 0;
    }
    labels = Label(dark, w, h, lab, parent);
    if (labels <= 0) {
        goto done;
    }
    first = (int*)malloc(sizeof(int) * (size_t)labels);
    up = (int*)malloc(sizeof(int) * (size_t)labels);
    border = (int*)calloc((size_t)labels, sizeof(int));
    box = (int*)malloc(sizeof(int) * 4 * (size_t)labels);
    if (first == NULL || up == NULL || border == NULL || box == NULL) {
        goto done;
    }
    for (i = 0; i < labels; i++) {
        first[i] = -1;
        box[4 * i] = w;
        box[4 * i + 1] = h;
        box[4 * i + 2] = -1;
        box[4 * i + 3] = -1;
    }
    for (i = 0; i < n; i++) {
        int l = lab[i];
        int x = i % w;
        int y = i / w;
        if (first[l] < 0) {
            first[l] = i;
        }
        if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
            border[l] = 1;
        }
        if (x < box[4 * l]) {
            box[4 * l] = x;
        }
        if (y < box[4 * l + 1]) {
            box[4 * l + 1] = y;
        }
        if (x > box[4 * l + 2]) {
            box[4 * l + 2] = x;
        }
        if (y > box[4 * l + 3]) {
            box[4 * l + 3] = y;
        }
    }
    for (i = 0; i < labels; i++) {
        up[i] = (border[i] || first[i] < w) ? -1 : lab[first[i] - w];
    }
    for (i = 0; i < labels && count < MAX_CAND; i++) {
        int p = up[i];
        /* i is a dark core whose parent light ring has a dark parent */
        if (!dark[first[i]] || p < 0 || up[p] < 0) {
            continue;
        }
        {
            int outer = up[p];
            int j;
            Finder f;
            QuadOf(lab, w, h, outer, p, box + 4 * outer, &f);
            if (f.area < 30.0) {
                continue;
            }
            for (j = 0; j < count; j++) {
                if (fabs(out[j].cen[0] - f.cen[0]) < 0.5 && fabs(out[j].cen[1] - f.cen[1]) < 0.5) {
                    break;
                }
            }
            if (j == count) {
                out[count++] = f;
            }
        }
    }
done:
    free(dark);
    free(lab);
    free(parent);
    free(first);
    free(up);
    free(border);
    free(box);
    return count;
}

/* Solve a 8x8 system in place (Gauss with partial pivoting). */
static int Solve8(double a[8][9])
{
    int i;
    int j;
    int k;
    for (i = 0; i < 8; i++) {
        int piv = i;
        for (j = i + 1; j < 8; j++) {
            if (fabs(a[j][i]) > fabs(a[piv][i])) {
                piv = j;
            }
        }
        if (fabs(a[piv][i]) < 1e-12) {
            return 0;
        }
        if (piv != i) {
            for (k = 0; k < 9; k++) {
                double t = a[i][k];
                a[i][k] = a[piv][k];
                a[piv][k] = t;
            }
        }
        for (j = 0; j < 8; j++) {
            double f;
            if (j == i) {
                continue;
            }
            f = a[j][i] / a[i][i];
            for (k = i; k < 9; k++) {
                a[j][k] -= f * a[i][k];
            }
        }
    }
    for (i = 0; i < 8; i++) {
        a[i][8] /= a[i][i];
    }
    return 1;
}

/* Least squares with h33 = 1: src module coords, dst pixels. */
static int Homography(const double (*src)[2], const double (*dst)[2], int n, double* hom)
{
    double ata[8][9];
    int i;
    int j;
    int k;
    memset(ata, 0, sizeof(ata));
    for (i = 0; i < n; i++) {
        double x = src[i][0];
        double y = src[i][1];
        double u = dst[i][0];
        double v = dst[i][1];
        double r0[9] = {x, y, 1, 0, 0, 0, -u * x, -u * y, u};
        double r1[9] = {0, 0, 0, x, y, 1, -v * x, -v * y, v};
        for (j = 0; j < 8; j++) {
            for (k = 0; k < 9; k++) {
                ata[j][k] += r0[j] * r0[k] + r1[j] * r1[k];
            }
        }
    }
    if (!Solve8(ata)) {
        return 0;
    }
    for (i = 0; i < 8; i++) {
        hom[i] = ata[i][8];
    }
    hom[8] = 1.0;
    return 1;
}

/* Exact affine from three point pairs: a[6] maps (x, y) -> (a0 x + a1 y + a2,
 * a3 x + a4 y + a5). */
static int Affine3(const double (*s)[2], const double (*d)[2], double* a)
{
    double det = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[2][0] - s[0][0]) * (s[1][1] - s[0][1]);
    int r;
    if (fabs(det) < 1e-9) {
        return 0;
    }
    for (r = 0; r < 2; r++) {
        double b1 = d[1][r] - d[0][r];
        double b2 = d[2][r] - d[0][r];
        double p = (b1 * (s[2][1] - s[0][1]) - b2 * (s[1][1] - s[0][1])) / det;
        double q = ((s[1][0] - s[0][0]) * b2 - (s[2][0] - s[0][0]) * b1) / det;
        a[3 * r] = p;
        a[3 * r + 1] = q;
        a[3 * r + 2] = d[0][r] - p * s[0][0] - q * s[0][1];
    }
    return 1;
}

static const double kIdeal[3][4][2] = {
    {{0, 0}, {7, 0}, {7, 7}, {0, 7}},
    {{14, 0}, {21, 0}, {21, 7}, {14, 7}},
    {{0, 14}, {7, 14}, {7, 21}, {0, 21}},
};
static const double kCentre[3][2] = {{3.5, 3.5}, {17.5, 3.5}, {3.5, 17.5}};

int qr_finder_homography(const uint8_t* gray, int w, int h, double* hom)
{
    Finder c[MAX_CAND];
    int n = Candidates(gray, w, h, c);
    double bestScore = 1e30;
    int pick[3] = {-1, -1, -1};
    int i;
    int j;
    int k;
    int t;
    double img[3][2];
    double aff[6];
    double src[12][2];
    double dst[12][2];
    int m = 0;

    if (n < 3) {
        return 0;
    }
    for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
            for (k = j + 1; k < n; k++) {
                int trio[3] = {i, j, k};
                double amax = c[i].area;
                double amin = c[i].area;
                double spread;
                if (c[j].area > amax) amax = c[j].area;
                if (c[k].area > amax) amax = c[k].area;
                if (c[j].area < amin) amin = c[j].area;
                if (c[k].area < amin) amin = c[k].area;
                spread = amax / amin;
                if (spread > 3.0) {
                    continue;
                }
                for (t = 0; t < 3; t++) {
                    int o0 = trio[(t + 1) % 3];
                    int o1 = trio[(t + 2) % 3];
                    int tl = trio[t];
                    double v1x = c[o0].cen[0] - c[tl].cen[0];
                    double v1y = c[o0].cen[1] - c[tl].cen[1];
                    double v2x = c[o1].cen[0] - c[tl].cen[0];
                    double v2y = c[o1].cen[1] - c[tl].cen[1];
                    double n1 = sqrt(v1x * v1x + v1y * v1y);
                    double n2 = sqrt(v2x * v2x + v2y * v2y);
                    double cosv;
                    double score;
                    if (n1 < 1e-6 || n2 < 1e-6) {
                        continue;
                    }
                    cosv = fabs((v1x * v2x + v1y * v2y) / (n1 * n2));
                    score = cosv + fabs(log(n1 / n2)) + 0.1 * log(spread);
                    if (score < bestScore) {
                        double cross = v1x * v2y - v1y * v2x;
                        bestScore = score;
                        pick[0] = tl;
                        pick[1] = cross > 0 ? o0 : o1;
                        pick[2] = cross > 0 ? o1 : o0;
                    }
                }
            }
        }
    }
    if (pick[0] < 0 || bestScore > 0.6) {
        return 0;
    }
    for (i = 0; i < 3; i++) {
        img[i][0] = c[pick[i]].cen[0];
        img[i][1] = c[pick[i]].cen[1];
    }
    if (!Affine3((const double (*)[2])img, kCentre, aff)) {
        return 0;
    }
    for (i = 0; i < 3; i++) {
        const Finder* f = &c[pick[i]];
        for (j = 0; j < 4; j++) {
            double mx = aff[0] * f->quad[j][0] + aff[1] * f->quad[j][1] + aff[2];
            double my = aff[3] * f->quad[j][0] + aff[4] * f->quad[j][1] + aff[5];
            double bd = 1e30;
            int bk = -1;
            for (k = 0; k < 4; k++) {
                double dx = kIdeal[i][k][0] - mx;
                double dy = kIdeal[i][k][1] - my;
                double d = sqrt(dx * dx + dy * dy);
                if (d < bd) {
                    bd = d;
                    bk = k;
                }
            }
            if (bd < 2.0) {
                src[m][0] = kIdeal[i][bk][0];
                src[m][1] = kIdeal[i][bk][1];
                dst[m][0] = f->quad[j][0];
                dst[m][1] = f->quad[j][1];
                m++;
            }
        }
    }
    if (m < 8) {
        return 0;
    }
    return Homography((const double (*)[2])src, (const double (*)[2])dst, m, hom);
}

int qr_rectify(const uint8_t* gray, int w, int h, uint8_t* out)
{
    double hm[9];
    int u;
    int v;
    if (!qr_finder_homography(gray, w, h, hm)) {
        return 0;
    }
    {
        /* output pixel (u, v) -> module ((u - QZ*PIX) / PIX, ...) -> image */
        const float inv = 1.0f / QR_RECT_PIX;
        const float off = -(float)QR_RECT_QZ;
        const float sx = (float)hm[0] * inv;
        const float sy = (float)hm[3] * inv;
        const float sz = (float)hm[6] * inv;
        for (v = 0; v < QR_RECT_SIDE; v++) {
            float my = v * inv + off;
            float X = (float)(hm[0] * off + hm[1] * my + hm[2]);
            float Y = (float)(hm[3] * off + hm[4] * my + hm[5]);
            float Z = (float)(hm[6] * off + hm[7] * my + hm[8]);
            uint8_t* row = out + v * QR_RECT_SIDE;
            for (u = 0; u < QR_RECT_SIDE; u++, X += sx, Y += sy, Z += sz) {
                float rz = 1.0f / Z;
                float x = X * rz;
                float y = Y * rz;
                int x0 = (int)floorf(x);
                int y0 = (int)floorf(y);
                float fx = x - x0;
                float fy = y - y0;
                float p00;
                float p01;
                float p10;
                float p11;
                if (x0 >= 0 && y0 >= 0 && x0 + 1 < w && y0 + 1 < h) {
                    const uint8_t* g = gray + y0 * w + x0;
                    p00 = g[0];
                    p01 = g[1];
                    p10 = g[w];
                    p11 = g[w + 1];
                } else {
#define PIXEL(xx, yy) (((xx) < 0 || (yy) < 0 || (xx) >= w || (yy) >= h) ? 255.0f : (float)gray[(yy) * w + (xx)])
                    p00 = PIXEL(x0, y0);
                    p01 = PIXEL(x0 + 1, y0);
                    p10 = PIXEL(x0, y0 + 1);
                    p11 = PIXEL(x0 + 1, y0 + 1);
#undef PIXEL
                }
                p00 += (p01 - p00) * fx;
                p10 += (p11 - p10) * fx;
                row[u] = (uint8_t)(p00 + (p10 - p00) * fy + 0.5f);
            }
        }
    }
    return 1;
}
