// rect_test FILE.pgm ... : for each 8-bit PGM, time qr_rectify (best of 5) and
// read the original and the rectified image with zxing-cpp.
// Prints CSV,file,found,rect_us,homography_us,zx_us,orig_text,rect_text
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <string>
#include <vector>

#include "ReadBarcode.h"
#include "qr_rectify.h"

static long long NowUs()
{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000LL + ts.tv_nsec / 1000;
}

static bool ReadPgm(const char* path, std::vector<uint8_t>& px, int& w, int& h)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        return false;
    }
    char magic[3] = {0};
    int maxv = 0;
    if (fscanf(fp, "%2s %d %d %d", magic, &w, &h, &maxv) != 4 || strcmp(magic, "P5") != 0 || maxv != 255) {
        fclose(fp);
        return false;
    }
    fgetc(fp);
    px.resize((size_t)w * h);
    bool ok = fread(px.data(), 1, px.size(), fp) == px.size();
    fclose(fp);
    return ok;
}

static std::string Read(const uint8_t* p, int w, int h)
{
    ZXing::ReaderOptions opt;
    opt.setFormats(ZXing::BarcodeFormat::QRCode);
    auto res = ZXing::ReadBarcodes(ZXing::ImageView(p, w, h, ZXing::ImageFormat::Lum), opt);
    for (auto& b : res) {
        if (b.isValid()) {
            return b.text();
        }
    }
    return "";
}

int main(int argc, char** argv)
{
    std::vector<uint8_t> out(QR_RECT_SIDE * QR_RECT_SIDE);
    for (int i = 1; i < argc; i++) {
        std::vector<uint8_t> px;
        int w = 0;
        int h = 0;
        if (!ReadPgm(argv[i], px, w, h)) {
            printf("CSV,%s,-1,0,0,,\n", argv[i]);
            continue;
        }
        long long best = -1;
        long long bestH = -1;
        int found = 0;
        for (int r = 0; r < 5; r++) {
            double hom[9];
            long long t0 = NowUs();
            qr_finder_homography(px.data(), w, h, hom);
            long long dt = NowUs() - t0;
            if (bestH < 0 || dt < bestH) {
                bestH = dt;
            }
        }
        for (int r = 0; r < 5; r++) {
            long long t0 = NowUs();
            found = qr_rectify(px.data(), w, h, out.data());
            long long dt = NowUs() - t0;
            if (best < 0 || dt < best) {
                best = dt;
            }
        }
        std::string orig = Read(px.data(), w, h);
        long long t0 = NowUs();
        std::string rect = found ? Read(out.data(), QR_RECT_SIDE, QR_RECT_SIDE) : "";
        long long zx = NowUs() - t0;
        printf("CSV,%s,%d,%lld,%lld,%lld,%s,%s\n", argv[i], found, best, bestH, zx, orig.c_str(), rect.c_str());
    }
    return 0;
}
