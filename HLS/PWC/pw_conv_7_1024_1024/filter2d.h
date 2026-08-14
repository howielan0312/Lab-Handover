typedef unsigned char U8;
typedef char I8;
typedef long long I64;

#pragma once

#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <ap_int.h>
#include "ap_axi_sdata.h"
#include "hls_stream.h"
#include "ap_int.h"

#define IMAGE_WIDTH      7
#define IMAGE_HEIGHT     7

#define IN_CHANNELS      1024
#define OUT_CHANNELS     1024

typedef ap_axiu<32, 0, 0, 0> S_U32;

extern "C" {
void pw_conv_7_1024_1024(hls::stream<S_U32> &in, hls::stream<S_U32> &out,
		ap_uint<128> *kernel,int *bias,
			 int out_zp, int multiplier, int shift);
}
