// Baseline: single-threaded C
#include "gauss.h"
int main(int argc, char **argv){
    int N,H,W; float *in = load_bin(argv[1],&N,&H,&W);
    float *out = (float*)malloc((size_t)N*H*W*4), k[KW*KW]; make_kernel(k);
    double t0 = now_ms();
    for (int i=0;i<N;i++) for (int y=0;y<H;y++) for (int x=0;x<W;x++){
        float a = 0.f;
        for (int dy=-R;dy<=R;dy++){ int yy=y+dy; yy = yy<0?0:(yy>=H?H-1:yy);
            for (int dx=-R;dx<=R;dx++){ int xx=x+dx; xx = xx<0?0:(xx>=W?W-1:xx);
                a += k[(dy+R)*KW+(dx+R)] * in[(size_t)i*H*W + yy*W + xx]; } }
        out[(size_t)i*H*W + y*W + x] = a;
    }
    double t = now_ms()-t0;
    report("cpu_serial_c", t, 0, 0, t);
    save_bin("out_cpu_serial_c.bin", out, N,H,W);
    return 0;
}
