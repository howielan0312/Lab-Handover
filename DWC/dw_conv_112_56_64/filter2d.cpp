#include <iostream>
using namespace std;
#include <math.h>
#include "filter2d.h"

static void LoadWeight(I8 *coeffs, I8 k_buf[9][CHANNELS]) {
	#pragma HLS INLINE off
	memcpy(k_buf, coeffs, CHANNELS*9);
}
static void LoadBias(int *bias, int bias_buf[CHANNELS]){
	#pragma HLS INLINE off
	memcpy(bias_buf, bias, CHANNELS*4);
}

static void Window2D(hls::stream<S_U32> &pixel_stream,
                     hls::stream<window_ch> &window_stream) {
	#pragma HLS INLINE off

    U8 LineBuffer[2][CHANNELS][PADDED_WIDTH];
	#pragma HLS ARRAY_PARTITION variable=LineBuffer dim=1 complete
	//#pragma HLS ARRAY_PARTITION variable=LineBuffer dim=2 complete

    U8 Window[CHANNELS][FILTER_V_SIZE][FILTER_H_SIZE];
	//#pragma HLS ARRAY_PARTITION variable=Window dim=1 complete

    const unsigned TOTAL_ITERS = PADDED_HEIGHT * PADDED_WIDTH * CHANNELS;

    update_window:
    for (unsigned n = 0; n < TOTAL_ITERS; n++) {
		//#pragma HLS LOOP_TRIPCOUNT min=415872 max=415872
		#pragma HLS PIPELINE II=1

        unsigned tmp = n;
        unsigned r   = tmp / (PADDED_WIDTH * CHANNELS);
        tmp          = tmp % (PADDED_WIDTH * CHANNELS);
        unsigned c   = tmp / CHANNELS;
        unsigned ch  = tmp % CHANNELS;

        U8 new_pixel;
        bool is_pad = (r == 0) || (r == PADDED_HEIGHT - 1) || (c == 0) || (c == PADDED_WIDTH - 1);

        if (is_pad) {
            new_pixel = 0;
        } else {
            S_U32 in = pixel_stream.read();
            new_pixel = (U8)(in.data & 0xFF);
        }

        // 只更新當前 channel 的 3x3 window
        for (int i = 0; i < FILTER_V_SIZE; i++) {
			#pragma HLS UNROLL
            for (int j = 0; j < FILTER_H_SIZE - 1; j++) {
				#pragma HLS UNROLL
                Window[ch][i][j] = Window[ch][i][j + 1];
            }
        }

        Window[ch][0][2] = LineBuffer[0][ch][c];
        Window[ch][1][2] = LineBuffer[1][ch][c];
        Window[ch][2][2] = new_pixel;

        // 更新 line buffer
        LineBuffer[0][ch][c] = LineBuffer[1][ch][c];
        LineBuffer[1][ch][c] = new_pixel;

        // 當前 channel 的 window 已經對應到輸出位置 (r-2, c-2)
        if (r >= 2 && c >= 2 && ((r - 2) % STRIDE == 0) && ((c - 2) % STRIDE == 0)) {
            window_ch outw;
            outw.ch = (U8)ch;
            for (int i = 0; i < FILTER_V_SIZE; i++) {
				#pragma HLS UNROLL
                for (int j = 0; j < FILTER_H_SIZE; j++) {
					#pragma HLS UNROLL
                    outw.pix[i][j] = Window[ch][i][j];
                }
            }
            window_stream.write(outw);
        }
    }
}

static void Filter2D(hls::stream<window_ch> &window_stream,
                     hls::stream<int> &acc_stream,
					 int bias[CHANNELS],
					 I8 coeffs[9][CHANNELS]) {
#pragma HLS INLINE off

filter_y:
    for (int y = 0; y < IMAGE_HEIGHT; y++) {
		//#pragma HLS LOOP_TRIPCOUNT min=112 max=112
		filter_x:
        for (int x = 0; x < IMAGE_WIDTH; x++) {
			//#pragma HLS LOOP_TRIPCOUNT min=112 max=112
        	filter_ch:
            for (int ch_expect = 0; ch_expect < CHANNELS; ch_expect++) {
				//#pragma HLS LOOP_TRIPCOUNT min=32 max=32
				#pragma HLS PIPELINE II=1
                window_ch w = window_stream.read();

                int sum = bias[ch_expect];

                for (int row = 0; row < FILTER_V_SIZE; row++) {
					#pragma HLS UNROLL
                    for (int col = 0; col < FILTER_H_SIZE; col++) {
						#pragma HLS UNROLL
                        U8 pixel = w.pix[row][col];
                        I8 coeff = coeffs[row * 3 + col][w.ch];
                        sum += pixel * coeff;
                    }
                }
                acc_stream.write(sum);
            }
        }
    }
}

static void Quant(hls::stream<int> &acc_stream,
				  hls::stream<S_U32> &out,
				  int out_zp, int multiplier, int shift){
#pragma HLS INLINE off


	for (int y = 0; y < IMAGE_HEIGHT; y++) {
		//#pragma HLS LOOP_TRIPCOUNT min=112 max=112
		filter_x:
		for (int x = 0; x < IMAGE_WIDTH; x++) {
			//#pragma HLS LOOP_TRIPCOUNT min=112 max=112
			filter_ch:
			for (int ch_expect = 0; ch_expect < CHANNELS; ch_expect++) {
				//#pragma HLS LOOP_TRIPCOUNT min=32 max=32
				#pragma HLS PIPELINE II=1
				I64 temp = acc_stream.read();

				temp = temp* multiplier;
				int S = shift + 31;

				I64 mask = ((I64)1 << S) - 1;
				I64 remainder = temp & mask;
				I64 threshold = (mask >> 1) + (temp < 0 ? 1 : 0);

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
							ch_expect == CHANNELS - 1) ? 1 : 0;
				out.write(out_s);
			}
		}
	}
}

extern "C" {
void dw_conv_112_56_64(hls::stream<S_U32> &in, hls::stream<S_U32> &out,
			 I8 *kernel, int *bias,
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

	#pragma HLS DATAFLOW

	hls::stream<window_ch> window_stream;
	#pragma HLS STREAM variable=window_stream depth=2
	hls::stream<int> acc_stream;
	#pragma HLS STREAM variable=acc_stream depth=2

	I8 k_buf[9][CHANNELS];
	#pragma HLS ARRAY_RESHAPE variable=k_buf dim=1 complete
#pragma HLS BIND_STORAGE variable=k_buf type=ram_2p impl=bram
	//#pragma HLS ARRAY_PARTITION variable=k_buf dim=2 complete
	int bias_buf[CHANNELS];
#pragma HLS BIND_STORAGE variable=bias_buf type=ram_2p impl=bram

	LoadWeight(kernel, k_buf);
	LoadBias(bias, bias_buf);
	Window2D(in, window_stream);
	Filter2D(window_stream, acc_stream, bias_buf, k_buf);
	Quant(acc_stream, out, out_zp, multiplier, shift);
}
}
