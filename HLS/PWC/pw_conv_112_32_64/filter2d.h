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

#define IMAGE_WIDTH      112
#define IMAGE_HEIGHT     112

#define IN_CHANNELS      32
#define OUT_CHANNELS     64

typedef ap_axiu<32, 0, 0, 0> S_U32;

extern "C" {
void pw_conv_112_32_64(hls::stream<S_U32> &in, hls::stream<S_U32> &out,
		ap_uint<128> *kernel,int *bias,
		 int out_zp,  int multiplier,  int shift);
}
