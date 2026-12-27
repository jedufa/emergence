// Device-only, invoked exactly once between development and challenge, even
// after extinction. Separate launches ensure a mutation-free challenge for
// all K, including when K does not divide the prefix length.
#pragma once
namespace {
__global__ void fork_worlds(std::uint8_t* rows,duet::Overlay* studies) {
    auto* row=rows+std::size_t(blockIdx.x)*row_bytes;
    auto& s=studies[blockIdx.x];
    s.digest[threadIdx.x]=duet::digest_lane(row,s,threadIdx.x);
    __syncthreads();
    for (int j=threadIdx.x;j<kCapacity;j+=kThreads) duet::branch(row,s,j);
}
}
