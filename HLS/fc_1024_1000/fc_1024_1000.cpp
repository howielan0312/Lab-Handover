#include <iostream>
using namespace std;
#include <math.h>
#include "fc_1024_1000.h"

// weights layout:
//   weights[oc][ic], row-major by output feature.
//   16 int8 weights are packed into one ap_uint<128> word.
//   total words = OUT_FEATURES * (IN_FEATURES / 16)
static void LoadWeight(ap_uint<128> *weights,
                       I8 w_buf[IN_FEATURES],
                       int oc) {
#pragma HLS INLINE off

    const int base = oc * (IN_FEATURES / 16);

    load_weight_words:
    for (int i = 0; i < IN_FEATURES / 16; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=64 max=64
        ap_uint<128> word = weights[base + i];

        unpack_weight:
        for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
            w_buf[i * 16 + k] = word.range(k * 8 + 7, k * 8);
        }
    }
}

static void LoadBias(int *bias,
                     int bias_buf[OUT_FEATURES]) {
#pragma HLS INLINE off
    memcpy(bias_buf, bias, OUT_FEATURES * sizeof(int));
}

static void LoadInput(hls::stream<S_U32> &src,
                      U8 in_vec[IN_FEATURES]) {
#pragma HLS INLINE off

    read_input:
    for (int i = 0; i < IN_FEATURES; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1024 max=1024
        in_vec[i] = src.read().data;
    }
}

static void Compute(I8 weights[IN_FEATURES],
                    U8 in_vec[IN_FEATURES],
                    int bias,
                    int &out) {
#pragma HLS INLINE off

    int partial[16];
#pragma HLS ARRAY_PARTITION variable=partial complete
#pragma HLS BIND_STORAGE variable=partial type=ram_1p impl=lutram

    init_partial:
    for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
        partial[k] = 0;
    }

    mac_features:
    for (int ic = 0; ic < IN_FEATURES; ic += 16) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=64 max=64
        for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
            partial[k] += in_vec[ic + k] * weights[ic + k];
        }
    }

    int acc = bias;

    reduce_partial:
    for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
        acc += partial[k];
    }

    out = acc;
}

static void FullyConnected(hls::stream<S_U32> &src,
                           hls::stream<int> &acc_stream,
                           int bias_buf[OUT_FEATURES],
                           ap_uint<128> *weights) {
#pragma HLS INLINE off

    I8 w_buf[IN_FEATURES];
#pragma HLS BIND_STORAGE variable=w_buf type=ram_t2p impl=bram
#pragma HLS ARRAY_PARTITION variable=w_buf type=cyclic dim=1 factor=16

    U8 in_vec[IN_FEATURES];
#pragma HLS BIND_STORAGE variable=in_vec type=ram_t2p impl=uram
#pragma HLS ARRAY_PARTITION variable=in_vec type=cyclic dim=1 factor=16

    LoadInput(src, in_vec);

    output_features:
    for (int oc = 0; oc < OUT_FEATURES; oc++) {
#pragma HLS LOOP_TRIPCOUNT min=1000 max=1000
        int sum_out;

        LoadWeight(weights, w_buf, oc);
        Compute(w_buf, in_vec, bias_buf[oc], sum_out);
        acc_stream.write(sum_out);
    }
}

static void Quant(hls::stream<int> &acc_stream,
                  hls::stream<S_U32> &out,
                  const int out_zp,
                  const int multiplier,
                  const int shift) {
#pragma HLS INLINE off

    const int S = shift + 31;
    const I64 mask = ((I64)1 << S) - 1;
    const I64 threshold_base = (mask >> 1);

    quant_outputs:
    for (int i = 0; i < OUT_FEATURES; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1000 max=1000
#pragma HLS PIPELINE II=1
        I64 temp = acc_stream.read();

        temp = temp * multiplier;

        I64 remainder = temp & mask;
        I64 threshold = threshold_base + (temp < 0 ? 1 : 0);

        temp = (temp >> S) + ((remainder > threshold) ? 1 : 0);
        temp = temp + out_zp;

        if (temp < 0) temp = 0;
        if (temp > 255) temp = 255;

        S_U32 out_s;
        out_s.data = (U8)temp;
        out_s.keep = -1;
        out_s.strb = -1;
        out_s.last = (i == OUT_FEATURES - 1) ? 1 : 0;
        out.write(out_s);
    }
}

extern "C" {
void fc_1024_1000(hls::stream<S_U32> &in,
                  hls::stream<S_U32> &out,
                  ap_uint<128> *weights,
                  int *bias,
                  int out_zp,
                  int multiplier,
                  int shift) {
#pragma HLS INTERFACE axis port=in
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE mode=m_axi offset=slave port=weights bundle=W
#pragma HLS INTERFACE mode=m_axi offset=slave port=bias    bundle=B
#pragma HLS INTERFACE mode=s_axilite port=weights    bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=bias       bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=out_zp     bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=multiplier bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=shift      bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=return     bundle=CTRL

    int bias_buf[OUT_FEATURES];
#pragma HLS BIND_STORAGE variable=bias_buf type=ram_t2p impl=bram

    const int out_zp_const     = out_zp;
    const int multiplier_const = multiplier;
    const int shift_const      = shift;

#pragma HLS DATAFLOW

    hls::stream<int> acc_stream;
#pragma HLS STREAM variable=acc_stream depth=16

    LoadBias(bias, bias_buf);
    FullyConnected(in, acc_stream, bias_buf, weights);
    Quant(acc_stream, out, out_zp_const, multiplier_const, shift_const);
}
}
