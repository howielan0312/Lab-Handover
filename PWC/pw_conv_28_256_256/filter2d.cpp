#include <iostream>
using namespace std;
#include <math.h>
#include "filter2d.h"

static void LoadWeight(ap_uint<128> *kernel,
					   I8 w_buf[IN_CHANNELS],
					   int oc){
#pragma HLS INLINE off

    int base = oc * (IN_CHANNELS / 16);

    for (int i = 0; i < IN_CHANNELS / 16; i++) {
#pragma HLS PIPELINE II=1
    	ap_uint<128> word = kernel[base + i];

        for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
            w_buf[i * 16 + k] = word.range(k * 8 + 7, k * 8);
        }
    }
}

static void LoadBias(int *bias, int bias_buf[OUT_CHANNELS]){
	#pragma HLS INLINE off
	memcpy(bias_buf, bias, OUT_CHANNELS*4);
}

static void Compute(I8 weights[IN_CHANNELS],
					U8 in_vec[IN_CHANNELS],
					int bias,
					int &out) {
	#pragma HLS INLINE off

	int partial[16];
	#pragma HLS ARRAY_PARTITION variable=partial complete
#pragma HLS BIND_STORAGE variable=partial type=ram_1p impl=lutram

	init:
	for (int k = 0; k < 16; k++) {
		#pragma HLS UNROLL
		partial[k] = 0;
	}

	mac_ic:
	for (int ic = 0; ic < IN_CHANNELS; ic += 16) {
		#pragma HLS PIPELINE II=1

		for (int k = 0; k < 16; k++) {
			#pragma HLS UNROLL
			partial[k] += in_vec[ic + k] * weights[ic + k];
		}
	}

	int acc = bias;

	reduce:
	for (int k = 0; k < 16; k++) {
		#pragma HLS UNROLL
		acc += partial[k];
	}

    out = acc;
}
static void PointwiseConv(hls::stream<S_U32> &src,
						  hls::stream<int> &acc_stream,
						  int bias_buf[OUT_CHANNELS],
						  ap_uint<128> *kernel) {
	#pragma HLS INLINE off

	I8 weights[IN_CHANNELS];
	#pragma HLS BIND_STORAGE variable=weights type=ram_t2p impl=bram
	#pragma HLS ARRAY_PARTITION variable=weights type=cyclic dim=1 factor=16

	U8 in_vec[IN_CHANNELS];
	#pragma HLS BIND_STORAGE variable=in_vec type=ram_t2p impl=uram
	#pragma HLS ARRAY_PARTITION variable=in_vec type=cyclic dim=1 factor=16

	pixel_y:
    for (int y = 0; y < IMAGE_HEIGHT; y++) {
		//#pragma HLS LOOP_TRIPCOUNT min=56 max=56
		pixel_x:
        for (int x = 0; x < IMAGE_WIDTH; x++) {
			//#pragma HLS LOOP_TRIPCOUNT min=56 max=56

            // 讀一個 pixel 的 32 個 channel，輸入順序是 HWC
            read_ic:
            for (int ic = 0; ic < IN_CHANNELS; ic++) {
				#pragma HLS PIPELINE II=1
				//#pragma HLS LOOP_TRIPCOUNT min=128 max=128

            	U8 in = src.read().data;
                in_vec[ic] = in;
            }

            write_oc:
            for (int oc = 0; oc < OUT_CHANNELS; oc++) {
				//#pragma HLS LOOP_TRIPCOUNT min=128 max=128

            	int sum = bias_buf[oc];
            	int sum_out;

				#pragma HLS DATAFLOW
            	LoadWeight(kernel, weights, oc);
                Compute(weights, in_vec, sum, sum_out);
                acc_stream.write(sum_out);
            }
        }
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

    for (int y = 0; y < IMAGE_HEIGHT; y++) {
		//#pragma HLS LOOP_TRIPCOUNT min=56 max=56
        for (int x = 0; x < IMAGE_WIDTH; x++) {
			//#pragma HLS LOOP_TRIPCOUNT min=56 max=56
            for (int ch_expect = 0; ch_expect < OUT_CHANNELS; ch_expect++) {
				//#pragma HLS LOOP_TRIPCOUNT min=128 max=128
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
                out_s.last = (y == IMAGE_HEIGHT - 1 &&
                              x == IMAGE_WIDTH  - 1 &&
                              ch_expect == OUT_CHANNELS - 1) ? 1 : 0;
                out.write(out_s);
            }
        }
    }
}

extern "C" {
void pw_conv_28_256_256(hls::stream<S_U32> &in, hls::stream<S_U32> &out,
						 ap_uint<128> *kernel,int *bias,
						 int out_zp, int multiplier, int shift) {
	#pragma HLS INTERFACE axis port=in
	#pragma HLS INTERFACE axis port=out
	#pragma HLS INTERFACE mode=m_axi offset=slave port=kernel bundle=W
	#pragma HLS INTERFACE mode=m_axi offset=slave port=bias   bundle=B
	#pragma HLS INTERFACE mode=s_axilite port=kernel 	 bundle=CTRL
	#pragma HLS INTERFACE mode=s_axilite port=bias  	 bundle=CTRL
	#pragma HLS INTERFACE mode=s_axilite port=out_zp     bundle=CTRL
	#pragma HLS INTERFACE mode=s_axilite port=multiplier bundle=CTRL
	#pragma HLS INTERFACE mode=s_axilite port=shift  	 bundle=CTRL
	#pragma HLS INTERFACE mode=s_axilite port=return 	 bundle=CTRL


	int bias_buf[OUT_CHANNELS];
	#pragma HLS BIND_STORAGE variable=bias_buf type=ram_t2p impl=bram

	const int out_zp_const     = out_zp;
	const int multiplier_const = multiplier;
	const int shift_const      = shift;

	#pragma HLS DATAFLOW

	hls::stream<int> acc_stream;
	#pragma HLS STREAM variable=acc_stream depth=1

	LoadBias(bias, bias_buf);
    PointwiseConv(in, acc_stream, bias_buf, kernel);
    Quant(acc_stream, out, out_zp_const, multiplier_const, shift_const);
}
}
