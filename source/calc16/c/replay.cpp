// Board replay of the preview side path on stored frames (no camera, no user).
// Same steps and helpers as qr_preview.cpp RunRect: zxing on the frame; if
// located and failed, nearest x4 + Otsu; bilinear 128 -> 256 + rectify; the
// network on the NPU + rectify.
//
//   replay MODEL.rknn MODE FRAME.pgm ...     MODE: seq | par | measure | early
//
// early follows qr_preview.cpp RunEarly: the NPU starts with par, then grid,
// bilinear, network output, bilinear + rectify, network + rectify.
//
// Prints CSV,file,loc,ok,side,grid,bi,birect,net,netrect,side_us,first_us,
// direct_us,grid_us,bi_us,birect_us,npu_us,net_us,netrect_us,text
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <string>
#include <vector>

#include "ReadBarcode.h"
#include "qr_rectify.h"
#include "rknn_api.h"

namespace {

constexpr int kNetIn = 128;
constexpr int kNetOut = 256;

long long NowUs()
{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000LL + ts.tv_nsec / 1000;
}

struct Hit {
    int located = 0;
    int ok = 0;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::string text;
};

void BoxFromPosition(const ZXing::Position& pos, int w, int h, Hit* hit)
{
    int minx = pos[0].x, miny = pos[0].y, maxx = minx, maxy = miny;
    for (int i = 1; i < 4; i++) {
        minx = std::min(minx, pos[i].x);
        miny = std::min(miny, pos[i].y);
        maxx = std::max(maxx, pos[i].x);
        maxy = std::max(maxy, pos[i].y);
    }
    int pad = std::max(std::max((maxx - minx) / 8, (maxy - miny) / 8), 4);
    minx = std::max(minx - pad, 0);
    miny = std::max(miny - pad, 0);
    maxx = std::min(maxx + pad, w);
    maxy = std::min(maxy + pad, h);
    if (maxx <= minx || maxy <= miny) {
        minx = 0, miny = 0, maxx = w, maxy = h;
    }
    hit->x0 = minx, hit->y0 = miny, hit->x1 = maxx, hit->y1 = maxy;
}

Hit Scan(const uint8_t* g, int w, int h)
{
    Hit hit;
    ZXing::ReaderOptions opt;
    opt.setFormats(ZXing::BarcodeFormat::QRCode);
    opt.setReturnErrors(true);
    auto res = ZXing::ReadBarcodes(ZXing::ImageView(g, w, h, ZXing::ImageFormat::Lum), opt);
    hit.located = res.empty() ? 0 : 1;
    for (size_t i = 0; i < res.size(); i++) {
        if (i == 0) {
            BoxFromPosition(res[i].position(), w, h, &hit);
        }
        if (res[i].isValid() && !res[i].text().empty()) {
            hit.ok = 1;
            hit.text = res[i].text();
            BoxFromPosition(res[i].position(), w, h, &hit);
            break;
        }
    }
    return hit;
}

void Otsu(uint8_t* p, int n)
{
    int hist[256] = {0};
    for (int i = 0; i < n; i++) hist[p[i]]++;
    double sum = 0;
    for (int t = 0; t < 256; t++) sum += (double)t * hist[t];
    int wB = 0, thresh = 0;
    double sumB = 0, best = -1;
    for (int t = 0; t < 256; t++) {
        wB += hist[t];
        if (wB == 0) continue;
        int wF = n - wB;
        if (wF == 0) break;
        sumB += (double)t * hist[t];
        double mB = sumB / wB, mF = (sum - sumB) / wF;
        double var = (double)wB * wF * (mB - mF) * (mB - mF);
        if (var > best) best = var, thresh = t;
    }
    for (int i = 0; i < n; i++) p[i] = p[i] > thresh ? 255 : 0;
}

std::vector<uint8_t> Bilinear(const uint8_t* src, int sw, int sh, int dw, int dh)
{
    std::vector<uint8_t> dst((size_t)dw * dh);
    for (int y = 0; y < dh; y++) {
        float fy = (y + 0.5f) * sh / dh - 0.5f;
        int y0 = std::min(std::max((int)floorf(fy), 0), sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = std::max(fy - y0, 0.f);
        for (int x = 0; x < dw; x++) {
            float fx = (x + 0.5f) * sw / dw - 0.5f;
            int x0 = std::min(std::max((int)floorf(fx), 0), sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = std::max(fx - x0, 0.f);
            float v = src[y0 * sw + x0] * (1 - wx) * (1 - wy) + src[y0 * sw + x1] * wx * (1 - wy)
                + src[y1 * sw + x0] * (1 - wx) * wy + src[y1 * sw + x1] * wx * wy;
            dst[(size_t)y * dw + x] = (uint8_t)std::min(std::max((int)(v + 0.5f), 0), 255);
        }
    }
    return dst;
}

struct Net {
    rknn_context ctx = 0;
    int inC = 1, outC = 1, outNchw = 1;
};

int ChannelsOf(const rknn_tensor_attr& a)
{
    if (a.n_dims != 4) return 1;
    return (int)(a.fmt == RKNN_TENSOR_NHWC ? a.dims[3] : a.dims[1]);
}

bool NetOpen(Net* n, const char* path)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    rewind(fp);
    std::vector<uint8_t> blob(len);
    bool ok = fread(blob.data(), 1, len, fp) == (size_t)len;
    fclose(fp);
    if (!ok || rknn_init(&n->ctx, blob.data(), (uint32_t)len, 0, nullptr) != 0) return false;
    rknn_tensor_attr in{}, out{};
    in.index = 0;
    out.index = 0;
    rknn_query(n->ctx, RKNN_QUERY_INPUT_ATTR, &in, sizeof(in));
    rknn_query(n->ctx, RKNN_QUERY_OUTPUT_ATTR, &out, sizeof(out));
    n->inC = std::min(std::max(ChannelsOf(in), 1), 3);
    n->outC = std::max(ChannelsOf(out), 1);
    n->outNchw = out.fmt != RKNN_TENSOR_NHWC;
    return true;
}

bool NetRun(Net* n, const uint8_t* small, uint8_t* big, int* us)
{
    long long t0 = NowUs();
    std::vector<uint8_t> buf((size_t)kNetIn * kNetIn * n->inC);
    for (int i = 0; i < kNetIn * kNetIn; i++)
        for (int c = 0; c < n->inC; c++) buf[(size_t)i * n->inC + c] = small[i];
    rknn_input in{};
    in.index = 0;
    in.buf = buf.data();
    in.size = (uint32_t)buf.size();
    in.type = RKNN_TENSOR_UINT8;
    in.fmt = RKNN_TENSOR_NHWC;
    if (rknn_inputs_set(n->ctx, 1, &in) != 0 || rknn_run(n->ctx, nullptr) != 0) return false;
    rknn_output out{};
    out.want_float = 1;
    out.index = 0;
    if (rknn_outputs_get(n->ctx, 1, &out, nullptr) != 0) return false;
    const float* f = (const float*)out.buf;
    int np = kNetOut * kNetOut;
    bool s255 = false;
    for (int i = 0; i < np; i += 64) {
        float v = n->outNchw ? f[i] : f[(size_t)i * n->outC];
        if (v > 1.5f || v < -0.5f) s255 = true;
    }
    for (int i = 0; i < np; i++) {
        float v = n->outNchw ? f[i] : f[(size_t)i * n->outC];
        if (s255) v /= 255.f;
        big[i] = (uint8_t)std::min(std::max((int)(v * 255.f + 0.5f), 0), 255);
    }
    rknn_outputs_release(n->ctx, 1, &out);
    *us = (int)(NowUs() - t0);
    return true;
}

struct NpuJob {
    Net* net;
    const uint8_t* small;
    uint8_t* big;
    int us;
    int ok;
};

void* NpuThread(void* a)
{
    NpuJob* j = (NpuJob*)a;
    j->ok = NetRun(j->net, j->small, j->big, &j->us);
    return nullptr;
}

void ReadWithRect(const uint8_t* img, int w, int h, uint8_t* rect, std::string* text, int* ok, int* rok,
    int* us, int* rus, bool always)
{
    long long t0 = NowUs();
    Hit hit = Scan(img, w, h);
    *us = (int)(NowUs() - t0);
    *ok = hit.ok;
    *rok = -1;
    *rus = -1;
    if (hit.ok && text->empty()) *text = hit.text;
    if (hit.ok && !always) return;
    t0 = NowUs();
    *rok = 0;
    if (qr_rectify(img, w, h, rect)) {
        Hit r = Scan(rect, QR_RECT_SIDE, QR_RECT_SIDE);
        *rok = r.ok;
        if (r.ok && text->empty()) *text = r.text;
    }
    *rus = (int)(NowUs() - t0);
}

bool TryRead(const uint8_t* img, int w, int h, bool rectify, uint8_t* rect, std::string* text, long long tSide,
    int* ok, int* us, int* firstUs)
{
    long long t0 = NowUs();
    Hit hit;
    if (!rectify) {
        hit = Scan(img, w, h);
    } else if (qr_rectify(img, w, h, rect)) {
        hit = Scan(rect, QR_RECT_SIDE, QR_RECT_SIDE);
    }
    *us = (int)(NowUs() - t0);
    *ok = hit.ok;
    if (hit.ok) {
        *text = hit.text;
        *firstUs = (int)(NowUs() - tSide);
    }
    return hit.ok;
}

bool ReadPgm(const char* path, std::vector<uint8_t>& px, int& w, int& h)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) return false;
    char magic[3] = {0};
    int maxv = 0;
    if (fscanf(fp, "%2s %d %d %d", magic, &w, &h, &maxv) != 4 || strcmp(magic, "P5") || maxv != 255) {
        fclose(fp);
        return false;
    }
    fgetc(fp);
    px.resize((size_t)w * h);
    bool ok = fread(px.data(), 1, px.size(), fp) == px.size();
    fclose(fp);
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: replay MODEL MODE FRAME...\n");
        return 2;
    }
    Net net;
    if (!NetOpen(&net, argv[1])) {
        fprintf(stderr, "model open failed\n");
        return 1;
    }
    const bool measure = !strcmp(argv[2], "measure");
    const bool early = !strcmp(argv[2], "early");
    const bool par = early || !strcmp(argv[2], "par");
    {
        std::vector<uint8_t> warm(kNetIn * kNetIn, 128), out(kNetOut * kNetOut);
        int us = 0;
        NetRun(&net, warm.data(), out.data(), &us);
    }
    std::vector<uint8_t> rect(QR_RECT_SIDE * QR_RECT_SIDE), big(kNetOut * kNetOut);
    for (int a = 3; a < argc; a++) {
        std::vector<uint8_t> y;
        int w = 0, h = 0;
        if (!ReadPgm(argv[a], y, w, h)) continue;
        int gridOk = -1, biOk = -1, biRectOk = -1, netOk = -1, netRectOk = -1;
        int gridUs = -1, biUs = -1, biRectUs = -1, npuUs = -1, netUs = -1, netRectUs = -1, firstUs = -1, side = 0;
        std::string text;
        long long tSide = NowUs();
        long long t0 = NowUs();
        Hit direct = Scan(y.data(), w, h);
        int directUs = (int)(NowUs() - t0);
        if (direct.ok) {
            text = direct.text;
            firstUs = directUs;
        }
        if (!direct.ok && direct.located) {
            int cw = direct.x1 - direct.x0, ch = direct.y1 - direct.y0;
            side = std::max(cw, ch);
            std::vector<uint8_t> crop((size_t)cw * ch);
            for (int r = 0; r < ch; r++)
                memcpy(&crop[(size_t)r * cw], &y[(size_t)(direct.y0 + r) * w + direct.x0], cw);
            std::vector<uint8_t> small = Bilinear(crop.data(), cw, ch, kNetIn, kNetIn);
            NpuJob job = {&net, small.data(), big.data(), -1, 0};
            pthread_t th;
            bool started = par && pthread_create(&th, nullptr, NpuThread, &job) == 0;
            t0 = NowUs();
            std::vector<uint8_t> grid((size_t)cw * 4 * ch * 4);
            for (int r = 0; r < ch * 4; r++)
                for (int c = 0; c < cw * 4; c++) grid[(size_t)r * cw * 4 + c] = crop[(size_t)(r / 4) * cw + c / 4];
            Otsu(grid.data(), (int)grid.size());
            Hit g = Scan(grid.data(), cw * 4, ch * 4);
            gridUs = (int)(NowUs() - t0);
            gridOk = g.ok;
            if (g.ok) {
                text = g.text;
                firstUs = (int)(NowUs() - tSide);
            }
            if (early) {
                bool done = g.ok;
                std::vector<uint8_t> bi;
                if (!done) {
                    bi = Bilinear(small.data(), kNetIn, kNetIn, kNetOut, kNetOut);
                    done = TryRead(bi.data(), kNetOut, kNetOut, false, rect.data(), &text, tSide, &biOk, &biUs, &firstUs);
                }
                if (started) {
                    pthread_join(th, nullptr);
                } else if (!done) {
                    job.ok = NetRun(&net, small.data(), big.data(), &job.us);
                }
                npuUs = job.us;
                if (!done && job.ok)
                    done = TryRead(big.data(), kNetOut, kNetOut, false, rect.data(), &text, tSide, &netOk, &netUs, &firstUs);
                if (!done && !bi.empty())
                    done = TryRead(bi.data(), kNetOut, kNetOut, true, rect.data(), &text, tSide, &biRectOk, &biRectUs,
                        &firstUs);
                if (!done && job.ok)
                    TryRead(big.data(), kNetOut, kNetOut, true, rect.data(), &text, tSide, &netRectOk, &netRectUs, &firstUs);
            } else {
                if (!g.ok || measure) {
                    std::vector<uint8_t> bi = Bilinear(small.data(), kNetIn, kNetIn, kNetOut, kNetOut);
                    bool before = !text.empty();
                    ReadWithRect(bi.data(), kNetOut, kNetOut, rect.data(), &text, &biOk, &biRectOk, &biUs, &biRectUs,
                        measure);
                    if (!before && !text.empty()) firstUs = (int)(NowUs() - tSide);
                }
                bool needNet = text.empty() || measure;
                if (started) {
                    pthread_join(th, nullptr);
                    npuUs = job.us;
                } else if (needNet) {
                    job.ok = NetRun(&net, small.data(), big.data(), &job.us);
                    npuUs = job.us;
                }
                if (needNet && job.ok) {
                    bool before = !text.empty();
                    ReadWithRect(big.data(), kNetOut, kNetOut, rect.data(), &text, &netOk, &netRectOk, &netUs,
                        &netRectUs, measure);
                    if (!before && !text.empty()) firstUs = (int)(NowUs() - tSide);
                }
            }
        }
        printf("CSV,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s\n", argv[a], direct.located, direct.ok,
            side, gridOk, biOk, biRectOk, netOk, netRectOk, (int)(NowUs() - tSide), firstUs, directUs, gridUs, biUs,
            biRectUs, npuUs, netUs, netRectUs, text.c_str());
        fflush(stdout);
    }
    rknn_destroy(net.ctx);
    return 0;
}
