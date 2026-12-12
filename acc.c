// OpenACC: same loops + directives. Compiled twice: -acc=gpu and -acc=multicore
#include "gauss.h"
static void blur(const float *restrict in, float *restrict out, const float *restrict k,
                 int N, int H, int W, double *kernel_ms){
    size_t n = (size_t)N*H*W;
    #pragma acc data copyin(in[0:n], k[0:KW*KW]) copyout(out[0:n])
    {
        double t0 = now_ms();
        #pragma acc parallel loop collapse(3) present(in, out, k)
        for (int i=0;i<N;i++) for (int y=0;y<H;y++) for (int x=0;x<W;x++){
            float a = 0.f;
            #pragma acc loop seq
            for (int dy=-R;dy<=R;dy++){ int yy=y+dy; yy = yy<0?0:(yy>=H?H-1:yy);
                #pragma acc loop seq
                for (int dx=-R;dx<=R;dx++){ int xx=x+dx; xx = xx<0?0:(xx>=W?W-1:xx);
                    a += k[(dy+R)*KW+(dx+R)] * in[(size_t)i*H*W + yy*W + xx]; } }
            out[(size_t)i*H*W + y*W + x] = a;
        }
        *kernel_ms = now_ms()-t0;   // parallel loop without async is synchronous
    }
}
int main(int argc, char **argv){
    int N,H,W; float *in = load_bin(argv[1],&N,&H,&W);
    float *out = (float*)malloc((size_t)N*H*W*4), k[KW*KW]; make_kernel(k);
    double km, ksum=0, tsum=0;
    blur(in,out,k,N,H,W,&km);                       // warm-up (device init)
    for (int r=0;r<REPS;r++){ double t0=now_ms(); blur(in,out,k,N,H,W,&km); tsum+=now_ms()-t0; ksum+=km; }
    double kavg=ksum/REPS, tavg=tsum/REPS;
    report(argv[2], kavg, -1, -1, tavg);             // h2d/d2h not separated: total - kernel = data movement
    char f[256]; snprintf(f,sizeof f,"out_%s.bin",argv[2]); save_bin(f,out,N,H,W);
    return 0;
}
