#include <iostream>
#include <iterator>

__global__ void AddVec(float* A, float* B, float* C, int n){
    uint i {threadIdx.x + blockDim.x*blockIdx.x};

    if (i<n){
        C[i]=A[i]+B[i];
    }

}

int main(){

    float a[5] {1,2,3,4,5};
    float b[5] {5,4,3,2,1};
    float c[5];


    float* A{nullptr};
    float* B{nullptr};
    float* C{nullptr};

    cudaMalloc(&A, 5*sizeof(float));
    cudaMalloc(&B, 5*sizeof(float));
    cudaMalloc(&C, 5*sizeof(float));

    cudaMemcpy(A, a, 5*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(B, b, 5*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(C, c, 5*sizeof(float), cudaMemcpyDefault);

    AddVec<<<1, 32>>>(A, B, C, 5);
    cudaDeviceSynchronize();
    
    cudaMemcpy(c,C,5*sizeof(float), cudaMemcpyDefault);

    for(int i{0}; i<5; i++){
    std::cout << c[i] << ",";
    }
    std::cout << "\n";
    std::cout<<"Hello World\n";

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}



