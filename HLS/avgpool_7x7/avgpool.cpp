#include <iostream>
#include <math.h>
#include "hls_stream.h"
#include "ap_axi_sdata.h"
using namespace std;

#define CH 1024
#define HEIGHT 7
#define WIDTH  7

typedef unsigned char U8;
typedef ap_axiu<32, 0, 0, 0> S_U32;

static void acc(hls::stream<S_U32> &in,
				int acc_buf[CH]) {
	#pragma HLS INLINE off

    const unsigned TOTAL_ITERS = HEIGHT * WIDTH * CH;

    update_window:
    for (unsigned n = 0; n < TOTAL_ITERS; n++) {
#pragma HLS DEPENDENCE variable=acc_buf inter false
		#pragma HLS PIPELINE II=1

        unsigned ch  = n % CH;

        U8 new_pixel;

        S_U32 temp = in.read();
        new_pixel = (U8)(temp.data & 0xFF);

        acc_buf[ch] += new_pixel;
    }
}

static void compute(hls::stream<S_U32> &out,
					int acc_buf[CH]){
	#pragma HLS INLINE off

	for (int i = 0; i < CH; i++) {
#pragma HLS DEPENDENCE variable=acc_buf inter false
		#pragma HLS LOOP_TRIPCOUNT min=1024 max=1024

		int temp = acc_buf[i];
		temp /= 49;

		S_U32 out_s;
		out_s.data = (U8)temp;
		out_s.keep = -1;
		out_s.strb = -1;
		out_s.last = (i == CH - 1) ? 1 : 0;
		out.write(out_s);
	}
}

extern "C" {
void avgpool(hls::stream<S_U32> &in, hls::stream<S_U32> &out) {
	#pragma HLS INTERFACE axis port=in
	#pragma HLS INTERFACE axis port=out
	#pragma HLS INTERFACE mode=s_axilite port=return 	 bundle=CTRL

	int acc_buf[CH] = {0};
	#pragma HLS BIND_STORAGE variable=acc_buf type=ram_t2p impl=bram

	acc(in, acc_buf);
	compute(out, acc_buf);
}
}
