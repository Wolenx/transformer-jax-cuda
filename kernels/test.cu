#include <cstdlib>
#include <iostream>

__global__ void AddVec(float* A, float* B, float* C, int n){
    uint i {threadIdx.x + blockDim.x*blockIdx.x};

    if (i<n){
        C[i]=A[i]+B[i];
    }

}

int main(){

    const uint N{1024*1024*1024*2*2-1};

    float* a = (float*)malloc(N*sizeof(float));
    float* b = (float*)malloc(N*sizeof(float));
    float* c = (float*)malloc(N*sizeof(float)); 

    for(int i{0}; i<N; i++){ a[i] = 1; }
    for(int i{0}; i<N; i++){ b[i] = 1; }

    float* A{nullptr};
    float* B{nullptr};
    float* C{nullptr};

    cudaMalloc(&A, N*sizeof(float));
    cudaMalloc(&B, N*sizeof(float));
    cudaMalloc(&C, N*sizeof(float));

    cudaMemcpy(A, a, N*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(B, b, N*sizeof(float), cudaMemcpyDefault);

    std::cout << "Starting on GPU\n";
    AddVec<<<1024, 1024>>>(A, B, C, N);
    cudaDeviceSynchronize();
    std::cout << "Finished on GPU\n";
    std::cout << "Starting on CPU\n";
    for(int i{0}; i<N; i++){c[i]=a[i]+b[i];}
    std::cout << "Finished on CPU\n";

    cudaMemcpy(c,C,N*sizeof(float), cudaMemcpyDefault);

    std::cout<<"Hello World\n";


    free(a);
    free(b);
    free(c);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}



