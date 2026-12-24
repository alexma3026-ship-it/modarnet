// rect_dump IN.pgm OUT.pgm
// Writes the qr_rectify image when the three finders are found.
// Prints found=1 or found=0. Does not change qr_rectify.
#include <stdio.h>
#include <vector>

#include "qr_rectify.h"

static bool ReadPgm(const char* path, std::vector<uint8_t>& px, int& w, int& h)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        return false;
    }
    char magic[3] = {0};
    int maxv = 0;
    if (fscanf(fp, "%2s %d %d %d", magic, &w, &h, &maxv) != 4 || magic[0] != 'P' || magic[1] != '5' || maxv != 255) {
        fclose(fp);
        return false;
    }
    fgetc(fp);
    px.resize((size_t)w * h);
    bool ok = fread(px.data(), 1, px.size(), fp) == px.size();
    fclose(fp);
    return ok;
}

static bool WritePgm(const char* path, const uint8_t* px, int w, int h)
{
    FILE* fp = fopen(path, "wb");
    if (!fp) {
        return false;
    }
    fprintf(fp, "P5\n%d %d\n255\n", w, h);
    bool ok = fwrite(px, 1, (size_t)w * h, fp) == (size_t)w * h;
    fclose(fp);
    return ok;
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: rect_dump IN.pgm OUT.pgm\n");
        return 2;
    }
    std::vector<uint8_t> px;
    int w = 0;
    int h = 0;
    if (!ReadPgm(argv[1], px, w, h)) {
        printf("found=0 read_fail\n");
        return 1;
    }
    std::vector<uint8_t> out(QR_RECT_SIDE * QR_RECT_SIDE);
    int found = qr_rectify(px.data(), w, h, out.data());
    if (!found) {
        printf("found=0\n");
        return 0;
    }
    if (!WritePgm(argv[2], out.data(), QR_RECT_SIDE, QR_RECT_SIDE)) {
        printf("found=1 write_fail\n");
        return 1;
    }
    printf("found=1\n");
    return 0;
}
