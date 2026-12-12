// CUDA C: naive (global memory), tiled (shared memory), tiled + pinned host memory, tiled + pinned + streams
#include "gauss.h"
#include <cuda_runtime.h>
#define BS 16
#define TW (BS + 2*R)
#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA error %s (line %d): %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
__constant__ float ck[KW*KW];   // filter weights in constant memory (broadcast to all threads)

__global__ void blur_naive(const float *__restrict__ in, float *__restrict__ out, int H, int W){
    int x = blockIdx.x*blockDim.x + threadIdx.x, y = blockIdx.y*blockDim.y + threadIdx.y, n = blockIdx.z;
    if (x >= W || y >= H) return;
    const float *img = in + (size_t)n*H*W; float a = 0.f;
    for (int dy=-R;dy<=R;dy++){ int yy=min(max(y+dy,0),H-1);
        for (int dx=-R;dx<=R;dx++){ int xx=min(max(x+dx,0),W-1);
            a += ck[(dy+R)*KW+(dx+R)] * img[yy*W+xx]; } }
    out[(size_t)n*H*W + y*W + x] = a;
}

__global__ void blur_tiled(const float *__restrict__ in, float *__restrict__ out, int H, int W){
    __shared__ float tile[TW][TW];               // 24x24 block of pixels: 16x16 + halo of R=4
    int n = blockIdx.z, bx = blockIdx.x*BS, by = blockIdx.y*BS;
    const float *img = in + (size_t)n*H*W;
    for (int i=threadIdx.y;i<TW;i+=BS) for (int j=threadIdx.x;j<TW;j+=BS){
        int yy=min(max(by+i-R,0),H-1), xx=min(max(bx+j-R,0),W-1);
        tile[i][j] = img[yy*W+xx]; }
    __syncthreads();                             // BEFORE the bounds check: every thread must reach it
    int y = by+threadIdx.y, x = bx+threadIdx.x;
    if (x < W && y < H){
        float a = 0.f;
        for (int dy=0;dy<KW;dy++) for (int dx=0;dx<KW;dx++)
            a += ck[dy*KW+dx] * tile[threadIdx.y+dy][threadIdx.x+dx];
        out[(size_t)n*H*W + y*W + x] = a;
    }
}

int main(int argc, char **argv){
    int N,H,W; float *h_in = load_bin(argv[1],&N,&H,&W);
    size_t n=(size_t)N*H*W, bytes=n*sizeof(float);
    float *h_out=(float*)malloc(bytes), k[KW*KW]; make_kernel(k);
    CK(cudaFree(0));                              // create context outside timing
    CK(cudaMemcpyToSymbol(ck, k, sizeof k));
    float *d_in,*d_out; CK(cudaMalloc(&d_in,bytes)); CK(cudaMalloc(&d_out,bytes));
    dim3 blk(BS,BS), grd((W+BS-1)/BS,(H+BS-1)/BS,N);
    cudaEvent_t e0,e1,e2,e3; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    // --- pageable memory, default stream: naive and tiled ---
    const char *names[2] = {"cuda_c_naive","cuda_c_tiled"};
    for (int v=0; v<2; v++){
        double s_h2d=0,s_k=0,s_d2h=0;
        for (int r=-1; r<REPS; r++){             // r=-1 is warm-up
            cudaEventRecord(e0);
            CK(cudaMemcpy(d_in,h_in,bytes,cudaMemcpyHostToDevice));
            cudaEventRecord(e1);
            if (v==0) blur_naive<<<grd,blk>>>(d_in,d_out,H,W); else blur_tiled<<<grd,blk>>>(d_in,d_out,H,W);
            CK(cudaGetLastError());
            cudaEventRecord(e2);
            CK(cudaMemcpy(h_out,d_out,bytes,cudaMemcpyDeviceToHost));
            cudaEventRecord(e3); cudaEventSynchronize(e3);
            float a,b,c; cudaEventElapsedTime(&a,e0,e1); cudaEventElapsedTime(&b,e1,e2); cudaEventElapsedTime(&c,e2,e3);
            if (r>=0){ s_h2d+=a; s_k+=b; s_d2h+=c; }
        }
        report(names[v], s_k/REPS, s_h2d/REPS, s_d2h/REPS, (s_h2d+s_k+s_d2h)/REPS);
        char f[256]; snprintf(f,sizeof f,"out_%s.bin",names[v]); save_bin(f,h_out,N,H,W);
    }

    // --- pinned host memory, split into chunks over NS streams (copy/compute overlap) ---
    float *p_in,*p_out; CK(cudaMallocHost(&p_in,bytes)); CK(cudaMallocHost(&p_out,bytes));
    memcpy(p_in,h_in,bytes);
    cudaStream_t s[4]; for (int i=0;i<4;i++) CK(cudaStreamCreate(&s[i]));
    int ns_list[2] = {1,4};
    for (int t=0; t<2; t++){
        int NS = ns_list[t], chunk = (N+NS-1)/NS; double tsum=0;
        for (int r=-1; r<REPS; r++){
            CK(cudaDeviceSynchronize()); double t0=now_ms();
            for (int i=0;i<NS;i++){
                int n0=i*chunk, nc = N-n0 < chunk ? N-n0 : chunk; if (nc<=0) break;
                size_t off=(size_t)n0*H*W, b=(size_t)nc*H*W*sizeof(float);
                dim3 g((W+BS-1)/BS,(H+BS-1)/BS,nc);
                CK(cudaMemcpyAsync(d_in+off,p_in+off,b,cudaMemcpyHostToDevice,s[i]));
                blur_tiled<<<g,blk,0,s[i]>>>(d_in+off,d_out+off,H,W);
                CK(cudaMemcpyAsync(p_out+off,d_out+off,b,cudaMemcpyDeviceToHost,s[i]));
            }
            CK(cudaDeviceSynchronize()); if (r>=0) tsum += now_ms()-t0;
        }
        char name[64]; snprintf(name,sizeof name,"cuda_c_tiled_pinned_%dstream%s",NS,NS>1?"s":"");
        report(name, -1, -1, -1, tsum/REPS);
        char f[256]; snprintf(f,sizeof f,"out_%s.bin",name); save_bin(f,p_out,N,H,W);
    }
    return 0;
}
