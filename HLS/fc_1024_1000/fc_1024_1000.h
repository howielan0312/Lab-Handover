#pragma once

#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <ap_int.h>
#include "ap_axi_sdata.h"
#include "hls_stream.h"

// Fully connected layer: 1024 inputs -> 1000 outputs
#define IN_FEATURES      1024
#define OUT_FEATURES     1000

// Backward-compatible aliases for helper functions
#define IN_CHANNELS      IN_FEATURES
#define OUT_CHANNELS     OUT_FEATURES

typedef unsigned char U8;
typedef char I8;
typedef long long I64;

typedef ap_axiu<32, 0, 0, 0> S_U32;

extern "C" {
void fc_1024_1000(hls::stream<S_U32> &in,
                  hls::stream<S_U32> &out,
                  ap_uint<128> *weights,
                  int *bias,
                  int out_zp,
                  int multiplier,
                  int shift);
}
