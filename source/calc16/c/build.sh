#!/bin/bash
# rect_test for the PC (WSL) and for the board (aarch64 glibc; on the board run
# through rknn-pack's ld-linux, as calc9's qr_pipe), with calc9's zxing-cpp
# 2.3.0 builds.
set -eu
GCC_BIN=/root/oh/linux/src/rk3588-linux/prebuilts/gcc/linux-x86/aarch64/gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu/bin
HERE=/mnt/d/project/papers/bigpaper/calc16/c
Z=/mnt/d/project/papers/bigpaper/calc9
gcc -O2 -std=c99 -Wall -Wextra -c "$HERE/qr_rectify.c" -o /tmp/qr_rectify_pc.o
g++ -O2 -std=c++17 -o "$HERE/rect_test_pc" "$HERE/rect_test.cpp" /tmp/qr_rectify_pc.o \
	-I "$HERE" -I "$Z/zxing-cpp/core/src" "$Z/build-pc/core/libZXing.a" -pthread
"$GCC_BIN/aarch64-none-linux-gnu-gcc" -O2 -std=c99 -Wall -c "$HERE/qr_rectify.c" -o /tmp/qr_rectify_a64.o
"$GCC_BIN/aarch64-none-linux-gnu-g++" -O2 -std=c++17 -o "$HERE/rect_test" "$HERE/rect_test.cpp" /tmp/qr_rectify_a64.o \
	-I "$HERE" -I "$Z/zxing-cpp/core/src" "$Z/build-aarch64/core/libZXing.a" -pthread \
	-static-libstdc++ -static-libgcc
"$GCC_BIN/aarch64-none-linux-gnu-g++" -O2 -std=c++17 -o "$HERE/replay" "$HERE/replay.cpp" /tmp/qr_rectify_a64.o \
	-I "$HERE" -I "$Z/zxing-cpp/core/src" -I /mnt/d/project/papers/bigpaper/code/userspace/include \
	"$Z/build-aarch64/core/libZXing.a" -L /mnt/d/project/papers/bigpaper/code/userspace/runtime -lrknnrt \
	-pthread -static-libstdc++ -static-libgcc
echo BUILD_OK
