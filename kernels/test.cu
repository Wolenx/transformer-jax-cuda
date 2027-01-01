#include <iostream>
#include <iterator>

__global__ void AddVec(float* A, float* B, float* C, int n){
    uint i {threadIdx.x + blockDim.x*blockIdx.x};

    if (i<n){
        C[i]=A[i]+B[i];
    }

}

int main(){

    float a[1024*1024];
    float b[1024*1024];
    float c[1024*1024]; 

    for(int i{0}; i<1024*1024; i++){ a[i] = 1; }
    for(int i{0}; i<1024*1024; i++){ b[i] = 1; }

    float* A{nullptr};
    float* B{nullptr};
    float* C{nullptr};

    cudaMalloc(&A, 1024*1024*sizeof(float));
    cudaMalloc(&B, 1024*1024*sizeof(float));
    cudaMalloc(&C, 1024*1024*sizeof(float));

    cudaMemcpy(A, a, 1024*1024*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(B, b, 1024*1024*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(C, c, 1024*1024*sizeof(float), cudaMemcpyDefault);

    AddVec<<<1024, 1024>>>(A, B, C, 1024*1024);
    cudaDeviceSynchronize();
    
    cudaMemcpy(c,C,1024*1024*sizeof(float), cudaMemcpyDefault);

    for(int i{0}; i<1024*1024; i++){
    std::cout << c[i] << ",";
    }
    std::cout << "\n";
    std::cout<<"Hello World\n";

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}



