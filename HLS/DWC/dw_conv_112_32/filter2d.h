typedef unsigned char U8;
typedef char I8;
typedef long long I64;

#pragma once

#include <stdio.h>
#include <string.h>
#include <assert.h>
#include "ap_axi_sdata.h"
#include "hls_stream.h"
#include "ap_int.h"

#define IMAGE_WIDTH      112
#define IMAGE_HEIGHT     112
#define PADDED_HEIGHT    (IMAGE_HEIGHT + 2)
#define PADDED_WIDTH     (IMAGE_WIDTH  + 2)

#define FILTER_V_SIZE    3
#define FILTER_H_SIZE    3
#define CHANNELS         32

#ifndef MIN
#define MIN(a,b) ((a<b)?a:b)
#endif
#ifndef MAX
#define MAX(a,b) ((a<b)?b:a)
#endif

typedef ap_axiu<32, 0, 0, 0> S_U32;

struct window_ch {
    U8 ch;
    U8 pix[FILTER_V_SIZE][FILTER_H_SIZE];
};

extern "C" {
void dw_conv_112_32(hls::stream<S_U32> &in, hls::stream<S_U32> &out,
			 I8 *kernel, int *bias,
			 int out_zp, int multiplier, int shift);
}
