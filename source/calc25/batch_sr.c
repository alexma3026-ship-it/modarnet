/* Run one INT8 RKNN model over a raw uint8 batch on the board.

   batch_sr model.rknn inputs.u8 count out.u8 times.bin

   inputs.u8 is count images, each H*W*C bytes, NHWC, matching the model input.
   out.u8 is count images of the float output scaled by 255 and clipped.
   times.bin is count little-endian int64 rknn_run microseconds.
   Prints FREQ, MEDIAN, P90, P99 and N. The first 3 runs of image 0 are warmup.
*/
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "rknn_api.h"

struct rknpu_action {
	uint32_t flags;
	uint32_t value;
};

#define DRM_IOCTL_BASE 'd'
#define DRM_COMMAND_BASE 0x40
#define DRM_IOCTL_RKNPU_ACTION \
	_IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 0, struct rknpu_action)

static int64_t now_us(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

static uint32_t read_freq_hz(void)
{
	struct rknpu_action args;
	int fd;

	fd = open("/dev/dri/renderD129", O_RDWR);
	if (fd < 0)
		return 0;
	memset(&args, 0, sizeof(args));
	args.flags = 2;
	if (ioctl(fd, DRM_IOCTL_RKNPU_ACTION, &args) < 0) {
		close(fd);
		return 0;
	}
	close(fd);
	return args.value;
}

static int cmp_i64(const void *a, const void *b)
{
	int64_t da = *(const int64_t *)a;
	int64_t db = *(const int64_t *)b;

	if (da < db)
		return -1;
	if (da > db)
		return 1;
	return 0;
}

static void hw_of(const rknn_tensor_attr *attr, uint32_t *h, uint32_t *w, uint32_t *c)
{
	*h = 0;
	*w = 0;
	*c = 1;
	if (attr->n_dims < 4)
		return;
	if (attr->dims[1] <= 4) {
		*c = attr->dims[1];
		*h = attr->dims[2];
		*w = attr->dims[3];
	} else {
		*h = attr->dims[1];
		*w = attr->dims[2];
		*c = attr->dims[3];
	}
}

static int run_one(rknn_context ctx, rknn_input *input, float *ftmp, uint8_t *u8,
		   uint32_t elems, int64_t *run_us)
{
	rknn_output output;
	int64_t t0, t1;
	uint32_t i;
	int ret;

	t0 = now_us();
	ret = rknn_inputs_set(ctx, 1, input);
	if (ret != 0)
		return ret;
	ret = rknn_run(ctx, NULL);
	t1 = now_us();
	if (ret != 0)
		return ret;
	memset(&output, 0, sizeof(output));
	output.want_float = 1;
	output.index = 0;
	ret = rknn_outputs_get(ctx, 1, &output, NULL);
	if (ret != 0 || !output.buf)
		return ret != 0 ? ret : -1;
	memcpy(ftmp, output.buf, (size_t)elems * sizeof(float));
	rknn_outputs_release(ctx, 1, &output);
	for (i = 0; i < elems; i++) {
		float v = ftmp[i] * 255.0f;

		if (v < 0.0f)
			v = 0.0f;
		if (v > 255.0f)
			v = 255.0f;
		u8[i] = (uint8_t)(v + 0.5f);
	}
	*run_us = t1 - t0;
	return 0;
}

int main(int argc, char **argv)
{
	rknn_context ctx = 0;
	rknn_tensor_attr in_attr, out_attr;
	rknn_input input;
	FILE *src, *dst, *tim;
	void *model = NULL;
	uint8_t *frame, *u8;
	float *ftmp;
	int64_t *runs, *sorted;
	uint32_t model_size = 0;
	uint32_t in_h, in_w, in_c, out_h, out_w, out_c, elems, in_bytes;
	long model_len;
	int count, i, ret, warmup;
	FILE *mf;

	if (argc != 6) {
		fprintf(stderr, "usage: batch_sr model inputs count out times\n");
		return 1;
	}
	count = atoi(argv[3]);
	if (count <= 0)
		return 1;
	mf = fopen(argv[1], "rb");
	if (!mf)
		return 1;
	if (fseek(mf, 0, SEEK_END) != 0) {
		fclose(mf);
		return 1;
	}
	model_len = ftell(mf);
	rewind(mf);
	model = malloc((size_t)model_len);
	if (!model || fread(model, 1, (size_t)model_len, mf) != (size_t)model_len) {
		fclose(mf);
		free(model);
		return 1;
	}
	fclose(mf);
	model_size = (uint32_t)model_len;
	ret = rknn_init(&ctx, model, model_size, 0, NULL);
	free(model);
	if (ret != 0) {
		fprintf(stderr, "rknn_init %d\n", ret);
		return 1;
	}
	memset(&in_attr, 0, sizeof(in_attr));
	in_attr.index = 0;
	if (rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)) != 0)
		return 1;
	memset(&out_attr, 0, sizeof(out_attr));
	out_attr.index = 0;
	if (rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr)) != 0)
		return 1;
	hw_of(&in_attr, &in_h, &in_w, &in_c);
	hw_of(&out_attr, &out_h, &out_w, &out_c);
	in_bytes = in_h * in_w * in_c;
	elems = out_h * out_w * out_c;
	if (in_bytes == 0 || elems == 0) {
		fprintf(stderr, "bad shape in %u out %u\n", in_bytes, elems);
		return 1;
	}
	frame = malloc(in_bytes);
	ftmp = malloc((size_t)elems * sizeof(float));
	u8 = malloc(elems);
	runs = malloc((size_t)count * sizeof(int64_t));
	if (!frame || !ftmp || !u8 || !runs)
		return 1;
	src = fopen(argv[2], "rb");
	dst = fopen(argv[4], "wb");
	tim = fopen(argv[5], "wb");
	if (!src || !dst || !tim)
		return 1;
	memset(&input, 0, sizeof(input));
	input.index = 0;
	input.buf = frame;
	input.size = in_bytes;
	input.pass_through = 0;
	input.type = RKNN_TENSOR_UINT8;
	input.fmt = RKNN_TENSOR_NHWC;
	if (fread(frame, 1, in_bytes, src) != in_bytes)
		return 1;
	rewind(src);
	for (warmup = 0; warmup < 3; warmup++) {
		int64_t ignore;

		if (run_one(ctx, &input, ftmp, u8, elems, &ignore) != 0)
			return 1;
	}
	for (i = 0; i < count; i++) {
		int64_t us;

		if (fread(frame, 1, in_bytes, src) != in_bytes) {
			fprintf(stderr, "short input at %d\n", i);
			return 1;
		}
		if (run_one(ctx, &input, ftmp, u8, elems, &us) != 0) {
			fprintf(stderr, "run failed at %d\n", i);
			return 1;
		}
		if (fwrite(u8, 1, elems, dst) != elems)
			return 1;
		if (fwrite(&us, sizeof(us), 1, tim) != 1)
			return 1;
		runs[i] = us;
		if (i % 200 == 0)
			fprintf(stderr, "img %d\n", i);
	}
	fclose(src);
	fclose(dst);
	fclose(tim);
	rknn_destroy(ctx);
	sorted = malloc((size_t)count * sizeof(int64_t));
	if (!sorted)
		return 1;
	memcpy(sorted, runs, (size_t)count * sizeof(int64_t));
	qsort(sorted, (size_t)count, sizeof(int64_t), cmp_i64);
	printf("FREQ %u\n", read_freq_hz());
	printf("SHAPE %u %u %u %u %u %u\n", in_h, in_w, in_c, out_h, out_w, out_c);
	printf("MEDIAN %lld\n", (long long)sorted[count / 2]);
	printf("P90 %lld\n", (long long)sorted[(count - 1) * 9 / 10]);
	printf("P99 %lld\n", (long long)sorted[(count - 1) * 99 / 100]);
	printf("N %d\n", count);
	free(sorted);
	free(runs);
	free(frame);
	free(ftmp);
	free(u8);
	return 0;
}
